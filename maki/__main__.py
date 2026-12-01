"""
Main entry point for the Maki framework CLI.

Usage:
    maki                              Print usage help.
    maki serve --config <file> [options]

serve options:
    --host HOST           Bind address (default: 127.0.0.1)
    --port PORT           Listen port  (default: 8100)
    --api-key KEY         Bearer token for auth (or set MAKI_API_KEY, which keeps it out of `ps`)
    --approver-key KEY    Bearer token for approvals only: /approvals and /loop/{id}/approval (or set
                          MAKI_APPROVER_KEY); must differ from the API key
    --max-body-mb MB      Largest request body accepted (default: 4)
    --max-concurrency N   Answer 503 beyond N requests in flight (default: unlimited)
    --graceful-timeout S  Seconds in-flight requests get to finish on shutdown (default: 30)
    --tls-cert FILE       TLS certificate file (enables HTTPS)
    --tls-key  FILE       TLS private-key file
"""
import argparse
import os
import sys

from .config import DEFAULT_MODEL, DEFAULT_OLLAMA_BASE_URL
from .logging_config import configure_logging
from .makiLLama import MakiLLama
from .agents import Agent, AgentManager

__all__ = ['MakiLLama', 'Agent', 'AgentManager']


def _is_loopback(host: str) -> bool:
    import ipaddress
    if host in ("localhost", ""):
        return host == "localhost"
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _resolve_api_key(args: argparse.Namespace) -> None:
    """Settle ``args.api_key``: the flag wins, else ``MAKI_API_KEY``. A key on the command line is visible to
    every user on the machine (``ps``) and lands in shell history, so say so."""
    if args.api_key:
        print("Warning: --api-key is visible in the process list; prefer the MAKI_API_KEY environment variable.",
              file=sys.stderr)
    else:
        args.api_key = os.environ.get("MAKI_API_KEY") or None
    if getattr(args, "approver_key", None):
        print("Warning: --approver-key is visible in the process list; prefer the MAKI_APPROVER_KEY environment "
              "variable.", file=sys.stderr)
    else:
        args.approver_key = os.environ.get("MAKI_APPROVER_KEY") or None


def _warn_if_exposed(args: argparse.Namespace) -> None:
    """Say loudly when the server is reachable beyond this machine without authentication."""
    if not args.api_key and not _is_loopback(args.host):
        print(f"WARNING: listening on {args.host} with no API key: anyone who can reach this port can run the "
              "agent and its plugins. Set MAKI_API_KEY (or --api-key), or bind to 127.0.0.1 behind a trusted "
              "proxy.", file=sys.stderr)
    if not args.api_key and not args.tls_cert and not _is_loopback(args.host):
        print("WARNING: no TLS either; requests and answers cross the network in clear text.", file=sys.stderr)


def _check_approver_key(args: argparse.Namespace, server_cfg) -> None:
    """The people who approve tool calls (``approvals:``) and loop iterations (``judge:``) should hold a key the
    callers do not. Exit when the approver key reuses the API key, or when tool approval is reachable beyond
    this machine without one; otherwise warn when approvals exist but anyone with the API key can answer them.
    (Loops predate the approver key, so a loop server without one still starts, with a warning.)"""
    approver_key = getattr(args, "approver_key", None)
    tool_approvals = _has_approvals(server_cfg.agent)
    loops = getattr(server_cfg, "judge", None) is not None
    forced_loop_gate = loops and getattr(getattr(server_cfg, "loop_caps", None), "require_approval", False) is True
    if not tool_approvals and not loops:
        if approver_key:
            print("Warning: an approver key is set but the config has neither an 'approvals:' nor a 'judge:' "
                  "section; it is not used.", file=sys.stderr)
        return
    if approver_key and args.api_key and approver_key == args.api_key:
        print("Error: the approver key is the same as the API key; then a caller approves its own tool calls "
              "and loops. Use a different MAKI_APPROVER_KEY.", file=sys.stderr)
        sys.exit(1)
    if approver_key:
        return
    if (tool_approvals or forced_loop_gate) and not _is_loopback(args.host):
        what = "tool approval is enabled (the config has an 'approvals:' section)" if tool_approvals else \
            "every loop needs approval (loop.require_approval: true)"
        print(f"Error: {what} and the server would listen on {args.host} without an approver key; then any "
              "caller could approve its own work. Set MAKI_APPROVER_KEY (and give it only to the people who "
              "approve), or bind to 127.0.0.1.", file=sys.stderr)
        sys.exit(1)
    what = " and ".join(w for w, on in (("tool calls", tool_approvals), ("loop iterations", loops)) if on)
    print(f"Warning: no approver key, so whoever can call this server can also approve its {what}. "
          "Set MAKI_APPROVER_KEY to keep approving to the people who hold it.", file=sys.stderr)


def _refuse_open_loops(args: argparse.Namespace, server_cfg) -> None:
    """Exit unless loops and approvals are off, or the server is loopback-only or has an API key."""
    if args.api_key or _is_loopback(args.host):
        return
    if _has_approvals(server_cfg.agent):
        print("Error: tool approval is enabled (the config has an 'approvals:' section) but the server would "
              f"listen on {args.host} without --api-key; anyone who can reach it could approve tool calls. "
              "Pass --api-key, bind to 127.0.0.1, or remove the 'approvals:' section.", file=sys.stderr)
        sys.exit(1)
    if server_cfg.judge is None:
        return
    print("Error: loops are enabled (the config has a 'judge:' section) but the server would listen on "
          f"{args.host} without --api-key; anyone who can reach it could start and approve loops. "
          "Pass --api-key, bind to 127.0.0.1, or remove the 'judge:' section.", file=sys.stderr)
    sys.exit(1)


def _has_approvals(agent) -> bool:
    from .tool_approval import ToolApproval
    return any(isinstance(i, ToolApproval) and i.store is not None for i in getattr(agent, "middleware", None) or ())


def _cmd_serve(args: argparse.Namespace) -> None:
    if args.tls_key and not args.tls_cert:
        print("Error: --tls-key requires --tls-cert", file=sys.stderr)
        sys.exit(1)

    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn is required. Install with: pip install 'maki-framework[distributed]'",
              file=sys.stderr)
        sys.exit(1)

    try:
        from .distributed.config_loader import load_server_config
        from .distributed.server import create_app
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        server_cfg = load_server_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        sys.exit(1)

    _resolve_api_key(args)
    _refuse_open_loops(args, server_cfg)
    _check_approver_key(args, server_cfg)
    _warn_if_exposed(args)

    max_body_mb = getattr(args, "max_body_mb", 4.0)
    max_concurrency = getattr(args, "max_concurrency", None)
    if max_body_mb <= 0 or (max_concurrency is not None and max_concurrency < 1) \
            or getattr(args, "graceful_timeout", 30.0) <= 0:
        print("Error: --max-body-mb, --max-concurrency and --graceful-timeout must be positive", file=sys.stderr)
        sys.exit(1)

    agent = server_cfg.agent
    approver_key = (getattr(args, "approver_key", None)
                    if _has_approvals(agent) or server_cfg.judge is not None else None)
    app = create_app(agent, api_key=args.api_key, judge=server_cfg.judge, loop_caps=server_cfg.loop_caps,
                     max_body_bytes=int(max_body_mb * 1024 * 1024), approver_key=approver_key)

    scheme = "https" if args.tls_cert else "http"
    print(f"Maki Agent Server — {agent.name!r} ({agent.role or 'no role'})")
    print(f"  Listening on  {scheme}://{args.host}:{args.port}")
    print(f"  Auth          {'Bearer token' if args.api_key else 'disabled (trusted network)'}")
    if approver_key:
        print("  Approver key  required for /approvals and /loop/{id}/approval")
    print(f"  TLS           {'enabled' if args.tls_cert else 'disabled'}")
    print(f"  Plugins       {list(agent.plugins.keys()) or 'none'}")
    loops = f"enabled (judge: {server_cfg.judge.name})" if server_cfg.judge else "disabled (no judge: section)"
    if server_cfg.judge and getattr(server_cfg.loop_caps, "require_approval", False) is True:
        loops += "; every loop needs approval"
    print(f"  Loops         {loops}")
    approvals = ("enabled (GET/POST /approvals; tasks go through /tasks)" if _has_approvals(agent)
                 else "disabled")
    print(f"  Approvals     {approvals}")

    # Without a bound, stopping the server (a deploy, a SIGTERM) waits for the slowest model call.
    uvicorn_kwargs: dict = {"host": args.host, "port": args.port,
                            "timeout_graceful_shutdown": getattr(args, "graceful_timeout", 30.0)}
    if max_concurrency is not None:
        uvicorn_kwargs["limit_concurrency"] = max_concurrency
    if args.tls_cert:
        uvicorn_kwargs["ssl_certfile"] = args.tls_cert
    if args.tls_key:
        uvicorn_kwargs["ssl_keyfile"] = args.tls_key
    uvicorn.run(app, **uvicorn_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="maki",
        description="Maki framework — multi-agent LLM interactions",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # maki serve
    serve = sub.add_parser("serve", help="Serve an agent over HTTP")
    serve.add_argument("--config", required=True, metavar="FILE",
                       help="Path to agent YAML config file")
    serve.add_argument("--host", default="127.0.0.1",
                       help="Bind host (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8100,
                       help="Listen port (default: 8100)")
    serve.add_argument("--api-key", default=None, metavar="KEY",
                       help="Bearer token for authentication (omit for open access)")
    serve.add_argument("--approver-key", default=None, metavar="KEY",
                       help="Bearer token for approving tool calls and loops only (or MAKI_APPROVER_KEY); "
                            "must differ from --api-key")
    serve.add_argument("--max-body-mb", type=float, default=4.0, metavar="MB",
                       help="Largest request body accepted, in MB (default: 4)")
    serve.add_argument("--max-concurrency", type=int, default=None, metavar="N",
                       help="Answer 503 when more than N requests are in flight (default: unlimited)")
    serve.add_argument("--graceful-timeout", type=float, default=30.0, metavar="S",
                       help="Seconds in-flight requests get to finish when the server is stopped (default: 30)")
    serve.add_argument("--tls-cert", default=None, metavar="FILE",
                       help="TLS certificate file — enables HTTPS when set")
    serve.add_argument("--tls-key", default=None, metavar="FILE",
                       help="TLS private-key file (required when --tls-cert is set)")

    # maki eval
    evaluate = sub.add_parser("eval", help="Compare models on a built-in or your own eval suite")
    from .eval import add_cli_arguments
    add_cli_arguments(evaluate)

    # maki trace
    trace = sub.add_parser("trace", help="Show the run traces an agent recorded with trace=")
    from .trace import add_cli_arguments as add_trace_arguments
    add_trace_arguments(trace)

    # maki approvals
    approvals = sub.add_parser("approvals", help="Answer tool calls waiting for approval (ToolApproval with a store)")
    from .tool_approval import add_cli_arguments as add_approval_arguments
    add_approval_arguments(approvals)

    args = parser.parse_args()
    configure_logging()

    if args.command == "serve":
        _cmd_serve(args)
    elif args.command == "approvals":
        from .tool_approval import run_cli as run_approvals_cli
        raise SystemExit(run_approvals_cli(args))
    elif args.command == "trace":
        from .trace import run_cli as run_trace_cli
        raise SystemExit(run_trace_cli(args))
    elif args.command == "eval":
        from .eval import run_cli
        raise SystemExit(run_cli(args))
    else:
        parser.print_help()
        print("\nExample:")
        print(f"  {DEFAULT_MODEL!r} via Ollama at {DEFAULT_OLLAMA_BASE_URL}")
        print("  from maki import MakiLLama")
        print("  from maki import Agent")


if __name__ == "__main__":
    main()
