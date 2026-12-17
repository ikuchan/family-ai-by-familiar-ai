"""`python -m cl_channel` で、cl が起動する stdio の口が上がる（環-bj）。

cl の起動のしかた（本人の手で・資料 code.claude.com/docs/en/channels-reference）：

    claude --dangerously-load-development-channels server:paju-channel

登録（`mcpServers` の名前が `paju-channel`）：

    { "mcpServers": { "paju-channel": {
        "type": "stdio",
        "command": "/path/to/.venv/bin/python", "args": ["-m", "cl_channel"],
        "cwd": "/path/to/family-ai-by-familiar-ai/mcp"
    }}}
"""

from __future__ import annotations

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
