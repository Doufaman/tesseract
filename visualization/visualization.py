"""
visualization.py — Tesseract A* search-trace viewer (Streamlit + Plotly).

Usage
-----
1) From your decoder script (e.g. src/main.py or src/algorithm.py),
   after a call to tesseract(), dump the recorded steps to JSON:

       import sys
       from pathlib import Path
       sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
       from visualization.visualization import save_trace
       from algorithm import _LAST_STEPS, tesseract

       tesseract(H, p, syndrome)               # populates _LAST_STEPS
       save_trace(_LAST_STEPS, "trace.json")

2) Launch the web viewer (from project root):

       streamlit run visualization/visualization.py -- --trace trace.json

   Open the printed URL in your browser. Use the slider to step through
   the search; dashed yellow arcs mark the A* "pop from elsewhere" jumps.

3) Programmatic access without Streamlit:

       from visualization.visualization import build_search_tree, load_trace
       steps = load_trace("trace.json")
       tree  = build_search_tree(steps)
       # tree["nodes"], tree["roots"], tree["goal_id"]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


# ===========================================================================
# 1. Trace I/O — usable from any file, no heavy deps required
# ===========================================================================

def save_trace(steps: list[dict], output_path: str | Path) -> Path:
    """
    Export the `_LAST_STEPS` list to a JSON file.

    Converts frozensets to sorted lists so the result is JSON-serialisable.

    Parameters
    ----------
    steps : list of dict
        Each dict has keys: F, g, h, f, x, path  (as written by tesseract()).
    output_path : str or Path
        Where to write the file. Parent dirs are created if missing.

    Returns
    -------
    Path
        Absolute path of the file just written.
    """
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serialised = []
    for i, step in enumerate(steps):
        serialised.append({
            "visit_index": i,
            "F":    sorted(int(e) for e in step["F"]),
            "g":    float(step["g"]),
            "h":    float(step["h"]),
            "f":    float(step["f"]),
            "x":    sorted(int(d) for d in step["x"]),
            "path": [int(e) for e in step["path"]],
        })

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(serialised, fh, indent=2)
    return output_path


def load_trace(input_path: str | Path) -> list[dict]:
    """Inverse of save_trace()."""
    with Path(input_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ===========================================================================
# 2. Tree reconstruction — pure-Python, no extra deps
# ===========================================================================

NODE_GOAL    = "goal"      # x == [], the solution
NODE_CHOSEN  = "chosen"    # ancestor of goal on the winning path
NODE_DEAD    = "dead"      # visited but not on the goal path


def _path_to_id(path: list[int]) -> str:
    """Canonical id derived from the path (order in which errors were added)."""
    return "(" + ",".join(str(e) for e in path) + ")"


def build_search_tree(steps: list[dict]) -> dict:
    """
    Reconstruct the A* search tree from a flat trace.

    Returns
    -------
    {
        "nodes":   dict[str, node_dict]   # keyed by canonical id
        "roots":   list[str]              # node ids with no parent (usually one: "()")
        "goal_id": str | None             # id of the success node, if any
    }

    Each `node_dict` is the original step dict augmented with:
        id            : str
        parent_id     : str | None
        children_ids  : list[str]
        added_error   : int | None     (the error added to reach this node)
        depth         : int            = len(path)
        type          : "goal" | "chosen" | "dead"
    """
    nodes: dict[str, dict] = {}

    # First pass: index by canonical id
    for step in steps:
        nid = _path_to_id(step["path"])
        nodes[nid] = {
            **step,
            "id":           nid,
            "parent_id":    None,
            "children_ids": [],
            "added_error":  step["path"][-1] if step["path"] else None,
            "depth":        len(step["path"]),
            "type":         NODE_DEAD,
        }

    # Second pass: hook up parent / children via the path prefix
    for nid, node in nodes.items():
        if node["depth"] == 0:
            continue
        parent_id = _path_to_id(node["path"][:-1])
        if parent_id in nodes:
            node["parent_id"] = parent_id
            nodes[parent_id]["children_ids"].append(nid)

    # Identify the goal: first popped node whose residual x is empty
    goal_id: str | None = None
    for step in steps:
        if not step["x"]:
            goal_id = _path_to_id(step["path"])
            break

    # Mark the chosen path: walk parent links from goal up to root
    if goal_id is not None:
        cur: str | None = goal_id
        first = True
        while cur is not None:
            nodes[cur]["type"] = NODE_GOAL if first else NODE_CHOSEN
            first = False
            cur = nodes[cur]["parent_id"]

    roots = [nid for nid, n in nodes.items() if n["parent_id"] is None]

    return {"nodes": nodes, "roots": roots, "goal_id": goal_id}


# ===========================================================================
# 3. Plotly figure builder — lazy-imports plotly & networkx
# ===========================================================================

_COLOR_MAP = {
    NODE_GOAL:   "#22c55e",   # green
    NODE_CHOSEN: "#3b82f6",   # blue
    NODE_DEAD:   "#ef4444",   # red
}


def build_plotly_figure(
    tree: dict,
    *,
    up_to_step: int | None = None,
    show_jump_arcs: bool = True,
):
    """
    Build a Plotly figure for the search tree.

    Parameters
    ----------
    tree : dict from build_search_tree()
    up_to_step : if not None, only show nodes with visit_index <= up_to_step
    show_jump_arcs : draw dashed arcs between consecutive pops whose nodes are
                     NOT in parent→child relation (A* "teleporting" to another
                     branch via the priority queue).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go
    import networkx as nx

    nodes = tree["nodes"]
    if up_to_step is None:
        visible = set(nodes.keys())
    else:
        visible = {nid for nid, n in nodes.items() if n["visit_index"] <= up_to_step}

    # Build a DiGraph of visible nodes
    G = nx.DiGraph()
    for nid in visible:
        G.add_node(nid)
    for nid in visible:
        pid = nodes[nid]["parent_id"]
        if pid is not None and pid in visible:
            G.add_edge(pid, nid)

    # Layered layout — depth on the y axis, ordered by visit_index within each depth
    depth_buckets: dict[int, list[str]] = {}
    for nid in visible:
        depth_buckets.setdefault(nodes[nid]["depth"], []).append(nid)
    pos: dict[str, tuple[float, float]] = {}
    for d, ids in depth_buckets.items():
        ids.sort(key=lambda i: nodes[i]["visit_index"])
        n = len(ids)
        for k, nid in enumerate(ids):
            pos[nid] = (k - (n - 1) / 2.0, -float(d))

    # --- tree edges (parent → child) ---
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1.5, color="#cbd5e1"),
        hoverinfo="none", showlegend=False,
    )

    # --- "teleport" arcs between consecutive pops in non-parent/child relation ---
    arc_x, arc_y = [], []
    if show_jump_arcs:
        ordered = sorted(
            (n for n in nodes.values() if n["id"] in visible),
            key=lambda n: n["visit_index"],
        )
        for prev, curr in zip(ordered, ordered[1:]):
            if curr["parent_id"] == prev["id"]:
                continue
            if prev["id"] in pos and curr["id"] in pos:
                x0, y0 = pos[prev["id"]]
                x1, y1 = pos[curr["id"]]
                arc_x += [x0, x1, None]
                arc_y += [y0, y1, None]
    jump_trace = go.Scatter(
        x=arc_x, y=arc_y, mode="lines",
        line=dict(width=1, color="#f59e0b", dash="dash"),
        hoverinfo="none", showlegend=False,
    )

    # --- nodes ---
    node_x, node_y, colors, hover, labels = [], [], [], [], []
    for nid in visible:
        n = nodes[nid]
        x, y = pos[nid]
        node_x.append(x); node_y.append(y)
        colors.append(_COLOR_MAP[n["type"]])
        # Label = error index added to reach this node;
        # ∅ for the root (no error chosen yet).
        if n["added_error"] is None:
            labels.append("∅")
        else:
            labels.append(f"e{n['added_error']}")
        hover.append(
            f"<b>visit #{n['visit_index']}</b><br>"
            f"type = {n['type']}<br>"
            f"added error = "
            f"{'∅ (root)' if n['added_error'] is None else 'e' + str(n['added_error'])}<br>"
            f"F = {n['F']}<br>"
            f"path = {n['path']}<br>"
            f"g = {n['g']:.3f}, h = {n['h']:.3f}, f = {n['f']:.3f}<br>"
            f"x = {n['x']}  (|x| = {len(n['x'])})"
        )
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=labels, textposition="middle center",
        textfont=dict(color="white", size=10),
        marker=dict(
            size=32, color=colors,
            line=dict(width=1.5, color="white"),
        ),
        hovertext=hover, hoverinfo="text",
        showlegend=False,
    )

    # --- legend dummies ---
    legend_traces = [
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=12, color=_COLOR_MAP[NODE_GOAL]),
                   name="goal (x = ∅)", showlegend=True),
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=12, color=_COLOR_MAP[NODE_CHOSEN]),
                   name="chosen path", showlegend=True),
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=12, color=_COLOR_MAP[NODE_DEAD]),
                   name="dead end", showlegend=True),
        go.Scatter(x=[None], y=[None], mode="lines",
                   line=dict(width=1, color="#f59e0b", dash="dash"),
                   name="PQ jump (pop elsewhere)", showlegend=True),
    ]

    fig = go.Figure(data=[edge_trace, jump_trace, node_trace, *legend_traces])
    fig.update_layout(
        height=650,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01,
                    bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


# ===========================================================================
# 4. Streamlit UI — only used when launched via `streamlit run ...`
# ===========================================================================

def render_viewer(trace_path: str | Path | None = None) -> None:
    """
    Render the Streamlit page. Lazy-imports streamlit so the rest of this
    module is usable from plain Python scripts without streamlit installed.
    """
    try:
        import streamlit as st
    except ImportError as e:
        raise RuntimeError(
            "streamlit is required for the viewer. "
            "Install with:  pip install streamlit plotly networkx"
        ) from e

    st.set_page_config(page_title="Tesseract Search Trace Viewer", layout="wide")
    st.title("Tesseract Search Trace Viewer")

    # ------------- sidebar: controls -------------
    with st.sidebar:
        st.header("Controls")

        # -- choose a trace directory (defaults to <project_root>/trace) --
        default_dir = Path(__file__).resolve().parent.parent / "trace"
        trace_dir_str = st.text_input(
            "Trace directory",
            value=str(default_dir),
            help="Folder containing the *.json trace files",
        )
        trace_dir = Path(trace_dir_str)

        # -- pick mode: dropdown of folder contents OR free-text path --
        mode = st.radio(
            "Source",
            options=["From folder", "Custom path"],
            horizontal=True,
        )

        chosen_path: str | None = None

        if mode == "From folder":
            if not trace_dir.exists() or not trace_dir.is_dir():
                st.error(f"Folder not found: {trace_dir}")
                st.stop()
            json_files = list(trace_dir.glob("*.json"))
            if not json_files:
                st.warning(f"No *.json files in {trace_dir}")
                st.stop()

            # Filename pattern: "<flag>_<n_steps>_<serial>.json"
            #   flag = 0 → decode success
            #   flag = 1 → decode failure (logical error)
            # Fallback: old "<n_steps>_<serial>.json" → flag = -1 (unknown)
            def _parse_name(p: Path) -> tuple[int, int]:
                """Return (flag, n_steps).  flag/-1 means unparseable."""
                parts = p.stem.split("_")
                try:
                    if len(parts) >= 3:
                        return (int(parts[0]), int(parts[1]))
                    if len(parts) >= 2:
                        # legacy "<n_steps>_<serial>"
                        return (-1, int(parts[0]))
                except (ValueError, IndexError):
                    pass
                return (-1, -1)

            FLAG_SUCCESS = 0
            FLAG_FAILURE = 1

            # ---- Filter by category (success / failure / all) ----
            category = st.radio(
                "Filter by result",
                options=["All", "🟢 Successful (flag = 0)", "🔴 Failed (flag = 1)"],
                index=0,
                help="Categorise files by the leading digit of the filename.",
            )

            n_success = sum(1 for p in json_files if _parse_name(p)[0] == FLAG_SUCCESS)
            n_failure = sum(1 for p in json_files if _parse_name(p)[0] == FLAG_FAILURE)
            n_other   = len(json_files) - n_success - n_failure
            st.caption(
                f"🟢 success: {n_success}   🔴 failure: {n_failure}"
                + (f"   ⚪ other: {n_other}" if n_other else "")
            )

            if category.startswith("🟢"):
                json_files = [p for p in json_files if _parse_name(p)[0] == FLAG_SUCCESS]
            elif category.startswith("🔴"):
                json_files = [p for p in json_files if _parse_name(p)[0] == FLAG_FAILURE]
            # "All" → no filter

            if not json_files:
                st.warning("No files match the selected category.")
                st.stop()

            # ---- Sort within the chosen category ----
            sort_order = st.selectbox(
                "Sort by step count",
                options=["descending (richest first)", "ascending (simplest first)", "filename"],
                index=0,
            )
            if sort_order.startswith("descending"):
                json_files.sort(key=lambda p: (-_parse_name(p)[1], p.name))
            elif sort_order.startswith("ascending"):
                json_files.sort(key=lambda p: (_parse_name(p)[1], p.name))
            else:
                json_files.sort(key=lambda p: p.name)

            # ---- Build labels: 🟢/🔴 icon + step count + filename ----
            labels = []
            for p in json_files:
                flag, ns = _parse_name(p)
                if flag == FLAG_SUCCESS:
                    icon = "🟢"
                elif flag == FLAG_FAILURE:
                    icon = "🔴"
                else:
                    icon = "⚪"
                steps_str = f"{ns:>5} steps" if ns >= 0 else "    ? steps"
                labels.append(f"{icon} {steps_str}  —  {p.name}")

            picked_idx = st.selectbox(
                f"Trace file  ({len(json_files)} shown)",
                options=list(range(len(json_files))),
                format_func=lambda i: labels[i],
                key="picked_file_idx",
            )
            chosen_path = str(json_files[picked_idx])

        else:  # Custom path
            default = trace_path if trace_path is not None else str(default_dir / "trace.json")
            chosen_path = st.text_input("Trace JSON path", value=str(default))

        # -- load the chosen file --
        try:
            steps = load_trace(chosen_path)
        except FileNotFoundError:
            st.error(f"Trace not found: {chosen_path}")
            st.info(
                "Generate traces by running `python src/main.py` — they land in "
                "the `trace/` folder."
            )
            st.stop()
        except json.JSONDecodeError as e:
            st.error(f"Could not parse JSON: {e}")
            st.stop()

        n = len(steps)
        st.success(f"Loaded {n} steps from `{Path(chosen_path).name}`")

        # Reset step_index whenever the user picks a different file
        if (
            "loaded_path" not in st.session_state
            or st.session_state.loaded_path != chosen_path
            or "step_index" not in st.session_state
            or st.session_state.step_index >= n
        ):
            st.session_state.loaded_path = chosen_path
            st.session_state.step_index = n - 1

        if n > 1:
            st.session_state.step_index = st.slider(
                "Show up to step (inclusive)",
                min_value=0, max_value=n - 1,
                value=st.session_state.step_index,
            )
        else:
            st.info("Only 1 step in this trace — slider disabled.")
            st.session_state.step_index = 0

        col_p, col_n = st.columns(2)
        with col_p:
            if st.button("◀ Prev", use_container_width=True) and st.session_state.step_index > 0:
                st.session_state.step_index -= 1
        with col_n:
            if st.button("Next ▶", use_container_width=True) and st.session_state.step_index < n - 1:
                st.session_state.step_index += 1

        show_jumps = st.checkbox("Show PQ-jump arcs", value=True)

        st.markdown("---")
        st.markdown("### Legend")
        st.markdown("- 🟢 **goal** — residual x = ∅, A* terminates here")
        st.markdown("- 🔵 **chosen** — on the path that led to goal")
        st.markdown("- 🔴 **dead** — visited, but not on the winning path")
        st.markdown("- 🟡 **dashed** — A* popped here from elsewhere in PQ")

    # ------------- main panel -------------
    tree = build_search_tree(steps)
    fig = build_plotly_figure(
        tree,
        up_to_step=st.session_state.step_index,
        show_jump_arcs=show_jumps,
    )

    main_col, info_col = st.columns([3, 1])

    with main_col:
        st.plotly_chart(fig, use_container_width=True)

    with info_col:
        st.subheader("Current node")
        cur = steps[st.session_state.step_index]
        st.metric("visit #", st.session_state.step_index)
        st.metric("|F|", len(cur["F"]))
        st.metric("|x|", len(cur["x"]))
        st.write(f"**g** = {cur['g']:.4f}  (actual cost)")
        st.write(f"**h** = {cur['h']:.4f}  (heuristic)")
        st.write(f"**f** = {cur['f']:.4f}  (priority)")
        st.write(f"**path** = `{cur['path']}`")
        st.write(f"**F** = `{cur['F']}`")
        st.write(f"**x** = `{cur['x']}`")

    # ------------- step list -------------
    with st.expander(f"Step list (showing 0 .. {st.session_state.step_index} of {n - 1})",
                     expanded=False):
        for i, s in enumerate(steps[: st.session_state.step_index + 1]):
            if not s["x"]:
                marker = "🟢"
            elif i == st.session_state.step_index:
                marker = "🔵"
            else:
                marker = "⚪"
            st.text(
                f"{marker} #{i:>3}  "
                f"|F|={len(s['F']):>2}  |x|={len(s['x']):>2}  "
                f"f={s['f']:>7.3f}  g={s['g']:>7.3f}  "
                f"path={s['path']}"
            )


# ===========================================================================
# Entry point — Streamlit invokes this module as a script
# ===========================================================================

def _parse_cli_trace_arg() -> str | None:
    """Pick up `--trace <path>` from sys.argv after the Streamlit `--` separator."""
    if "--trace" in sys.argv:
        idx = sys.argv.index("--trace")
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return None


if __name__ == "__main__":
    render_viewer(_parse_cli_trace_arg())
