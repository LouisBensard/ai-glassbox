"""minigpt/serve/scheduler.py — who goes into the next pass (M5 build Stage 4; chapter steps 3, 18–21).

  Sequence        one request's serving state: its tokens so far (prompt, then
                  generated), how many of them are in the cache, its place in line
  StaticBatcher   step 18's baseline: a group of B requests is admitted together,
                  prefilled together, and decoded until its longest member finishes;
                  nobody joins mid-group
  Scheduler       steps 19–21 (and 33 with a prefix cache): the batch is re-formed every pass (continuous
                  batching).  admit() lets waiting requests in, first come first
                  served, while free blocks >= ceil(P / b) + 1; schedule_step() puts
                  every running request's next token in the pass, then fills what is
                  left of the token budget with prompt chunks (chunked prefill); when
                  a running request needs a block and none is free, preempt() stops
                  the most recently admitted one, frees its blocks, and puts it back
                  at the front of the queue to be recomputed (prefill of its prompt plus
                  everything it had generated — exact, because the model is
                  deterministic given the tokens)

Both policies return a pass as [(Sequence, [token ids])] for serve/forward.py::forward_step.
"""
from __future__ import annotations

import math
from collections import deque


class Sequence:
    """A request inside the server.  tokens = prompt ids + generated ids; the next
    pass must feed tokens[n_cached:].  The cache never holds the last generated
    token until the next pass feeds it back (step 10)."""

    def __init__(self, seq_id, prompt_ids: list[int], n_max: int):
        self.id = seq_id
        self.prompt_len = len(prompt_ids)
        self.tokens = list(prompt_ids)
        self.n_max = n_max
        self.n_cached = 0
        self.generated: list[int] = []
        self.preemptions = 0
        self.finished = False
        self.prefix_hit = 0                               # prompt tokens taken from the prefix cache (step 33)
        self.indexed = False                              # its prompt blocks are in the prefix cache

    @property
    def prefilled(self) -> bool:
        """True once everything but the newest token is in the cache: from then on
        each pass feeds exactly one token (decode)."""
        return self.n_cached == len(self.tokens) - 1 and len(self.generated) > 0

    def pending(self) -> list[int]:
        return self.tokens[self.n_cached:]


class Scheduler:
    """Continuous batching over a paged cache (steps 19–21)."""

    def __init__(self, cache, max_batch: int = 256, token_budget: int | None = None, prefix_cache=None):
        self.cache, self.max_batch, self.token_budget = cache, max_batch, token_budget
        self.prefix = prefix_cache                        # serve/prefix_cache.py, or None (Stage 6)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []                 # in admission order: the newest is last
        self.preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def admit(self) -> int:
        """Step 21's admission rule, first come first served: the request at the head
        of the queue starts if its prompt's blocks plus one more are free.  A request
        that does not fit blocks the ones behind it (no overtaking).  Returns how
        many were admitted."""
        n = 0
        b = self.cache.block_size
        # blocks already promised: the prompt chunks that admitted requests have not written yet
        promised = sum(self.cache.blocks_needed(s.id, len(s.pending())) for s in self.running if not s.prefilled)
        while self.waiting and len(self.running) < self.max_batch:
            seq = self.waiting[0]
            hit_blocks, hit = [], 0
            if self.prefix is not None and seq.id not in self.cache.tables:
                hit_blocks, hit = self.prefix.lookup(seq.tokens)    # step 33: leading blocks already computed
            need = math.ceil((len(seq.tokens) - hit) / b) + 1
            if self.prefix is not None and self.cache.alloc.n_free - promised < need:
                self.prefix.evict_lru(promised + need, protect=hit_blocks)
            if self.cache.alloc.n_free - promised < need:
                break
            if hit:
                self.cache.adopt(seq.id, hit_blocks, hit)
                seq.n_cached, seq.prefix_hit = hit, hit
            if self.prefix is not None:
                self.prefix.record(len(seq.tokens), hit)
            promised += need - 1
            self.running.append(self.waiting.popleft())
            n += 1
        return n

    def _room(self, seq: Sequence, n: int, reserved: int) -> bool:
        """True if seq can append n positions with `reserved` blocks already claimed by
        earlier rows of this pass, evicting unused prefix blocks if that helps."""
        need = self.cache.blocks_needed(seq.id, n)
        if self.cache.alloc.n_free - reserved < need and self.prefix is not None:
            self.prefix.evict_lru(reserved + need)
        return self.cache.alloc.n_free - reserved >= need

    def preempt(self, seq: Sequence) -> None:
        """Stop seq, release its blocks, and queue it first for recomputation."""
        self.cache.free(seq.id)
        seq.n_cached = 0
        seq.preemptions += 1
        self.preemptions += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence) -> None:
        """Step 16: release at once — the blocks go back to the free list now."""
        seq.finished = True
        self.running.remove(seq)
        self.cache.free(seq.id)

    def schedule_step(self, token_budget: int | None = None) -> list[tuple[Sequence, list[int]]]:
        """One pass (steps 19–20).  Every decoding request contributes one token; the
        rest of the token budget, if any, goes to prompt chunks in admission order:
        c_k = min(budget - n_decode, prompt tokens still to prefill)."""
        budget = token_budget if token_budget is not None else self.token_budget
        self.admit()
        rows: list[tuple[Sequence, list[int]]] = []
        reserved = 0                                      # blocks the rows chosen so far will take
        for seq in list(self.running):                    # decode rows, oldest first
            if seq not in self.running or not seq.prefilled:
                continue
            while not self._room(seq, 1, reserved):       # out of blocks: preempt the newest (step 21)
                victim = self.running[-1]
                self.preempt(victim)
                if victim is seq:
                    break
            if seq in self.running:
                rows.append((seq, seq.pending()))
                reserved += self.cache.blocks_needed(seq.id, 1)
        left = math.inf if budget is None else budget - len(rows)
        for seq in self.running:                          # prompt chunks, oldest first
            if seq.prefilled or left <= 0:
                continue
            todo = seq.pending()
            chunk = int(min(left, len(todo)))
            while chunk > 0 and not self._room(seq, chunk, reserved):
                chunk -= 1                                # take what the free blocks allow this pass
            if chunk > 0:
                rows.append((seq, todo[:chunk]))
                reserved += self.cache.blocks_needed(seq.id, chunk)
                left -= chunk
        return rows


class StaticBatcher:
    """Step 18's baseline.  A group of up to B waiting requests starts only when the
    previous group has completely finished; the group's prompts go through in one
    pass; then one decode pass per token until its longest member is done.  The
    build's ragged forward pass computes neither padding nor finished rows, so this
    baseline is kinder than the static batching the chapter prices: its loss shows
    up only as fewer tokens per pass and as waiting."""

    def __init__(self, cache, batch: int = 4):
        self.cache, self.batch = cache, batch
        self.waiting: deque[Sequence] = deque()
        self.group: list[Sequence] = []
        self.running = self.group                         # the Engine reads .running
        self.preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.group)

    def finish(self, seq: Sequence) -> None:
        seq.finished = True
        self.cache.free(seq.id)                           # its slot idles until the whole group is done

    def schedule_step(self, token_budget: int | None = None) -> list[tuple[Sequence, list[int]]]:
        if all(s.finished for s in self.group):
            self.group.clear()
            while self.waiting and len(self.group) < self.batch:
                self.group.append(self.waiting.popleft())
        return [(s, s.pending()) for s in self.group if not s.finished]
