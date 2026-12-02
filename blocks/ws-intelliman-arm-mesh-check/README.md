# IntelliMan · arm mesh check

Reports the UR 3MF's parts and renders the arm shaded three ways (raw, current pipeline, candidate fix).

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-intelliman-arm-mesh-check` · version 3 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `in` The UR's 3MF | Files (3mf) | Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `files` Renders | Files (png) |  |
| `result` Result | Metrics (json) |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
