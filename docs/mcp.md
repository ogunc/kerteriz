# MCP server for AI agents

kerteriz runs as a server of the Model Context Protocol (MCP), so an AI agent can use it
without shell access: read the file formats and the docs, write a model, validate it, run it
and read the results. The server is a thin layer over the same command functions the
[command line](cli.md) uses: every tool returns the same JSON document as
`kerteriz COMMAND --json`, and a text part with the report the command line prints.

The server works inside one folder, the root. It reads and writes nothing outside it.

## Starting it

The server needs the optional extra `mcp` (the official MCP Python SDK):

```text
pip install kerteriz[mcp]
kerteriz mcp --root /path/to/project
```

`kerteriz mcp` serves over stdio: the client starts it as a child process and talks to it on
its stdin and stdout. It runs until the client closes the connection.

| option | meaning |
| --- | --- |
| `--root DIR` | the folder the server may read and write (required: without it the server refuses to start, exit code 2) |
| `--max-samples N` | the most samples a tool may ask for (default 200000) |
| `--max-evaluations N` | the most model evaluations of one optimization search or Sobol analysis (default 50000) |

Without the extra, `kerteriz mcp` exits with code 1 and the message
``the MCP server needs the optional extra mcp; install it with `pip install kerteriz[mcp]` ``.

## Client configuration

Most MCP clients take a server as a command and its arguments. A generic configuration:

```json
{
  "mcpServers": {
    "kerteriz": {
      "command": "kerteriz",
      "args": ["mcp", "--root", "/path/to/project"]
    }
  }
}
```

Give the full path of `kerteriz` (for example `/path/to/venv/bin/kerteriz`) when the client
does not run in the environment kerteriz is installed in. From Python, the server is
`kerteriz.mcp_server.create_server(root)`, an `MCPServer` of the SDK.

## Tools

One tool per command, with the same names and options as the command line (`import-schedule`
is `import_schedule`), and three tools for files. Paths are relative to the root.

| tool | command | use it to | returns |
| --- | --- | --- | --- |
| `validate` | `validate` | check a model, tree, diagram or schedule before running it | kind, name and counts, or an error that says what to fix |
| `schema` | `schema` | get the JSON Schema of a file kind before writing one | the schema |
| `simulate` | `simulate` | run a Monte Carlo simulation of a model, schedule or tree | run information (seed included), summary, probabilities, saved folder |
| `show` | `show` | read a folder saved by `simulate`, `optimize` or `predict` | the saved run and summary; a predictor from its info.json only |
| `sensitivity` | `sensitivity` | find which inputs drive an output (result, tornado, sobol) | a table ranking the inputs |
| `optimize` | `optimize` | find the best decisions of a model, or its efficient frontier | decisions, objective, constraints; or the frontier table |
| `solve` | `solve` | roll back a decision tree or influence diagram | value, policy, rendered tree, value of information and of control, or DOT text |
| `schedule` | `schedule` | compute the critical path and, with `simulate`, schedule risk | baseline, critical tasks, duration percentiles, task criticality |
| `import_schedule` | `import-schedule` | convert an XML exchange format or XER plan to a schedule | import report and schedule, written as YAML to `output` when given |
| `fit` | `fit` | fit distributions to a column of a data file | ranking and the best fit as a model input |
| `describe` | `describe` | understand the columns of a data file | statistics per column |
| `forecast` | `forecast` | forecast a time series | method, forecast with intervals, holdout accuracy |
| `predict` | `predict` | learn to predict one column from the others | chosen method, comparison, test scores |
| `report` | `report` | write a self contained HTML report of a file or saved result | kind, title, chart count and size; the HTML, or the `.html` file written to `output` |
| `chart` | `chart` | draw one chart of a file or saved result as SVG | kind, title, the numbers drawn; the SVG, or the `.svg` file written to `output` |
| `write_file` | | write a text file you drafted | path and size |
| `read_file` | | read a text file | its content |
| `list_files` | | find files by a glob pattern such as `**/*.yaml` | paths and sizes |

Every tool that reads a YAML file takes either `path` or `content`, the YAML text itself.
With `content`, the model's data paths are relative to the root; with `path`, to the file's
folder, as on the command line. Options keep their command line names in snake case:
`risk_tolerance`, `max_evaluations`; lists are JSON arrays (`percentiles: [10, 50, 90]`,
`candidates: ["normal", "gamma"]`) and `solve` takes `set` as an object
(`{"oil_price": 80}`). `optimize` also takes `max_evaluations`, at most the server's limit
(and the limit when not given).

A result has two parts: the JSON document as structured content and the command line's text
report as a text part. Warnings are in the document's `warnings` list and at the end of the
text. An error comes back as a tool error, not a crash: its structured content and text are
the command line's JSON error, with the same type and message:

```json
{"error": {"type": "ModelError", "message": "input 'a': invalid parameters for 'normal': Normal.__init__() missing 1 required positional argument: 'std'"}}
```

## Resources

| URI | content |
| --- | --- |
| `kerteriz://schema/model`, `kerteriz://schema/tree`, `kerteriz://schema/diagram`, `kerteriz://schema/schedule` | the JSON Schema of each file kind |
| `kerteriz://docs/NAME` | each page of these docs, such as `kerteriz://docs/model` and `kerteriz://docs/mcp` |
| `kerteriz://examples/NAME/FILE` | each file of the examples, such as `kerteriz://examples/project_cost/model.yaml` |

The docs and examples ship in the wheel, so the resources work from an installed package.

## Prompts

| prompt | argument | what it guides |
| --- | --- | --- |
| `build_risk_model` | `description` | from a plain description to a validated, simulated model: read the schema, draft, write, validate, fix, simulate with a seed, check stability, report the results with the seed |
| `review_model` | `path` | a review of an existing model for common weaknesses: unbounded distributions for physical quantities, missing correlations, too few samples, no convergence check |

## The root rule and the limits

- Every path a tool takes is resolved, `..` and symbolic links included, and must lie inside
  the root; otherwise the tool returns the error `PathOutsideRoot`. This holds for reading
  and for writing: absolute paths elsewhere, `../` and a link pointing outside are refused.
- The data files a model reads must lie inside the root too, and so must the files a saved
  simulation folder points to (its `run.json`).
- `read_file` and `write_file` handle `.yaml`, `.yml`, `.csv`, `.json` and `.md` files of at
  most 1 MB (`FileTypeNotAllowed`, `LimitExceeded`). `list_files` lists at most 1000 files and
  skips hidden ones.
- Tools write only where told to: `save` folders, the `output` of `import_schedule`, and the
  `output` of `report` and `chart`, which must end in `.html` and `.svg` respectively
  (`FileTypeNotAllowed` otherwise).
- No tool loads a pickled file: `show` describes a saved predictor from its `info.json`, and
  no tool takes a predictor file. A saved predictor is for the Python library, on files you
  trust.
- Samples above `--max-samples` (`n` of `simulate`, `sensitivity`, `schedule`, `report`,
  `chart`) and
  evaluations above `--max-evaluations` (`max_evaluations` of `optimize`, which applies to
  each search of a frontier; `n * (k + 2)` of a Sobol analysis of `k` inputs) are refused with
  `LimitExceeded` and a message stating the limit.
- The server runs one command at a time.

## A worked conversation

A user asks: "Our roof repair covers 80 to 140 square metres, most likely 100, at 40 to 60 per
square metre, most likely 45. How likely is it to cost more than 6000?" The agent's tool calls:

1. `read_resource kerteriz://schema/model` and `kerteriz://docs/model`: the format of a model.
2. `write_file` with `path: "roof/model.yaml"` and the drafted model:

   ```yaml
   name: roof_repair
   inputs:
     area: {type: pert, low: 80, mode: 100, high: 140}
     rate: {type: pert, low: 40, mode: 45, high: 60}
   outputs:
     cost: area * rate
   ```

3. `validate` with `path: "roof/model.yaml"`: valid, 2 inputs, 1 output. Had it failed, the
   error message names the field to fix; the agent fixes the file and validates again.
4. `simulate` with `path: "roof/model.yaml"`, `n: 20000`, `seed: 42`,
   `probability: ["cost > 6000"]` and `save: "roof/run"`: the summary of `cost` and
   `P(cost > 6000)`.
5. `simulate` again with `seed: 43`: the probability barely moves, so 20000 samples are
   enough.
6. `sensitivity` with `output: "cost"` and `seed: 42`: which of area and rate matters more.
7. The answer to the user: the probability, the P10 to P90 range of the cost, the model file
   and the seed, so the run can be repeated with `show` on `roof/run` or on the command line.
