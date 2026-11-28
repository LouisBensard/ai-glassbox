"""M8 — agents: a tool loop and a Model Context Protocol client, with no agent framework.

Modules, in dependency order (see WALKTHROUGH.md for the chapter step behind each):
  seed          builds the Halden Supply workspace and record store (Stage 0)
  tools         the three tools: search_files, query_records, calculate (Stage 1)
  tasks         the ten tasks and the checker (Stage 1)
  mcp_server    the tool server, speaking MCP over stdio (Stage 2)
  mcp_client    the dual-era MCP client (Stage 2)
  models        the model interface and the scripted model (Stage 3)
"""
