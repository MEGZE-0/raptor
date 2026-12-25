# bash completion for raptor (RAPTOR) — install as
# /usr/share/bash-completion/completions/raptor or source from ~/.bashrc.
_raptor() {
    local cur prev words cword
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    local cmds="home models ls list fit doctor ram serve stop ps chat c dashboard web dash engines bench qualify pull run learn train verify dedupe gc space report config cfg atlas version service"

    if [[ $COMP_CWORD -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "$cmds --version --help" -- "$cur") )
        return 0
    fi

    local cmd="${COMP_WORDS[1]}"
    case "$cmd" in
        serve)
            if [[ "$prev" == "--auth" ]]; then return 0; fi
            COMPREPLY=( $(compgen -W "--ctx --kv --port --host --auth --new-key --api-key --parallel --mmproj --embeddings --lora --no-lora --vision --no-vision --jinja --no-jinja --no-free-ram --dry-run --print-only --wait --timeout --force" -- "$cur") )
            ;;
        chat|c)
            COMPREPLY=( $(compgen -W "--ctx --kv --attach --api-key --auto-stop --no-free-ram --plain --no-anim --inline --no-mouse --session --show-thinking --hide-thinking --offline --no-search --no-save --deep --vision --no-vision" -- "$cur") )
            ;;
        run)
            COMPREPLY=( $(compgen -W "--model --ctx --kv --max-tokens --temperature --system --think --attach --attach-server --api-key --no-start --auto-stop --no-lora --no-free-ram --timeout --json --no-learn --enhance --no-enhance --no-reflect --explain" -- "$cur") )
            ;;
        learn)
            if [[ $COMP_CWORD -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "status explain history log show diff skills teach forget undo revert reset train export enable disable" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "--json --name --tag --confidence --from --to --yes --dry-run --out --format --min-score --val-fraction" -- "$cur") )
            fi
            ;;
        train)
            if [[ $COMP_CWORD -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "status list ls run use off remove rm eval setup explain" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "--json --dry-run --model --data --epochs --lora-r --lora-alpha --lr --max-seq --batch --grad-accum --seed --min-gain --eval-prompts --min-score --val-fraction --backend --no-4bit --merge --no-gguf --force --yes --torch-index" -- "$cur") )
            fi
            ;;
        pull)
            COMPREPLY=( $(compgen -W "qwen2.5-0.5b qwen3-0.6b qwen3-4b qwen3-8b qwen2.5-vl-3b nomic-embed qwen3-coder-30b gpt-oss-20b devstral-small --list --dest --file --include --revision --token --dry-run --no-verify --no-resume --force --json" -- "$cur") )
            ;;
        doctor)
            COMPREPLY=( $(compgen -W "--json --quick --disk --disk-mb --strict --verbose" -- "$cur") )
            ;;
        bench|qualify)
            COMPREPLY=( $(compgen -W "--ctx --kv --prompt-tokens --gen-tokens --repeat --json --dry-run --no-save" -- "$cur") )
            ;;
        verify)
            COMPREPLY=( $(compgen -W "--hash --json" -- "$cur") )
            ;;
        dedupe)
            COMPREPLY=( $(compgen -W "--apply --hardlink --deep --json" -- "$cur") )
            ;;
        gc)
            COMPREPLY=( $(compgen -W "--apply --days --json" -- "$cur") )
            ;;
        space)
            COMPREPLY=( $(compgen -W "--no-dupes --json" -- "$cur") )
            ;;
        report)
            COMPREPLY=( $(compgen -W "--out --json --no-doctor --full --ctx --kv --open" -- "$cur") )
            ;;
        models|ls|list)
            COMPREPLY=( $(compgen -W "--json --refresh --all --ctx --kv" -- "$cur") )
            ;;
        fit)
            COMPREPLY=( $(compgen -W "--ctx --kv --json" -- "$cur") )
            ;;
        ram)
            if [[ $COMP_CWORD -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "status top plan clean log --json --dry-run --safe --full --deep --mode --clean --min-mib --protect" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "--json --dry-run --safe --full --deep --mode --clean --min-mib --protect" -- "$cur") )
            fi
            ;;
        ps|engines|config|cfg)
            COMPREPLY=( $(compgen -W "--json" -- "$cur") )
            ;;
        dashboard|web|dash)
            COMPREPLY=( $(compgen -W "--port --host" -- "$cur") )
            ;;
        *)
            COMPREPLY=()
            ;;
    esac
    return 0
}
complete -F _raptor raptor
