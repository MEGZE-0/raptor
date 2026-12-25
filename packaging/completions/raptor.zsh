#compdef raptor
# zsh completion for raptor (RAPTOR) — install as
# /usr/share/zsh/vendor-completions/_raptor or in a directory on $fpath.

_raptor() {
    local -a commands
    commands=(
        'home:overview of hardware, models and quick commands'
        'models:list local models with placement plans'
        'fit:placement plan for one model or all models'
        'doctor:hardware, engine, models, config health check'
        'ram:RAM status, safe-clean planning and cleaning'
        'serve:launch llama-server from the fit plan'
        'stop:stop the managed llama-server'
        'ps:show managed server status'
        'chat:terminal chat (KineT-rex TUI) with a managed server'
        'dashboard:web console + local JSON API'
        'engines:list discovered llama.cpp engines'
        'bench:measured speed with llama-bench'
        'qualify:measure a model and teach the planner the real speed'
        'pull:download a preset or Hugging Face GGUF'
        'run:one-shot prompt'
        'learn:self-learning harness (status, diff, history, teach, export, undo/revert)'
        'train:optional LoRA fine-tuning (setup, run, list, use, off, remove, eval)'
        'verify:check model files and raptor-pull.json manifests'
        'dedupe:find byte-identical model files and hardlink them'
        'gc:clean stale .part downloads, temp files and old logs'
        'space:disk usage of model folders and free space'
        'report:self-contained machine + models + measurements report'
        'config:show or edit configuration'
        'atlas:print the path of MODEL-ATLAS.html'
        'version:print version'
    )

    if (( CURRENT == 2 )); then
        _describe -t commands 'raptor command' commands
        return
    fi

    local cmd="${words[2]}"
    local -a opts
    case "$cmd" in
        serve) opts=(--ctx --kv --port --host --auth --new-key --api-key --parallel --mmproj --embeddings --lora --no-lora --vision --no-vision --jinja --no-jinja --no-free-ram --dry-run --print-only --wait --timeout --force) ;;
        chat|c) opts=(--ctx --kv --attach --api-key --auto-stop --no-free-ram --plain --no-anim --inline --no-mouse --session --show-thinking --hide-thinking --offline --no-search --no-save --deep --vision --no-vision) ;;
        run) opts=(--model --ctx --kv --max-tokens --temperature --system --think --attach --attach-server --api-key --no-start --auto-stop --no-lora --no-free-ram --timeout --json --no-learn --enhance --no-enhance --no-reflect --explain) ;;
        learn) opts=(status explain history log show diff skills teach forget undo revert reset train export enable disable --json --name --tag --confidence --from --to --yes --dry-run --out --format --min-score --val-fraction) ;;
        train) opts=(status list ls run use off remove rm eval setup explain --json --dry-run --model --data --epochs --lora-r --lora-alpha --lr --max-seq --batch --grad-accum --seed --min-gain --eval-prompts --min-score --val-fraction --backend --no-4bit --merge --no-gguf --force --yes --torch-index) ;;
        pull) opts=(--list --dest --file --include --revision --token --dry-run --no-verify --no-resume --force --json) ;;
        doctor) opts=(--json --quick --disk --disk-mb --strict --verbose) ;;
        bench|qualify) opts=(--ctx --kv --prompt-tokens --gen-tokens --repeat --json --dry-run --no-save) ;;
        verify) opts=(--hash --json) ;;
        dedupe) opts=(--apply --hardlink --deep --json) ;;
        gc) opts=(--apply --days --json) ;;
        space) opts=(--no-dupes --json) ;;
        report) opts=(--out --json --no-doctor --full --ctx --kv --open) ;;
        models|ls|list) opts=(--json --refresh --all --ctx --kv) ;;
        fit) opts=(--ctx --kv --json) ;;
        ram) opts=(--json --dry-run --safe --full --deep --mode --clean --min-mib --protect) ;;
        ps|engines|config|cfg) opts=(--json) ;;
        dashboard|web|dash) opts=(--port --host) ;;
    esac
    _arguments -s $opts '*:argument:_files'
}

_raptor "$@"
