# rpmbuild spec for ktx (RAPTOR - local AI cockpit) - built from the PyInstaller binary.
#
#   rpmbuild --define "ktx_version 2.4.0" --define "ktx_binary /abs/path/dist/ktx" -bb packaging/linux/kinetrex-super.spec
#
# packaging/linux/build-packages.sh fills the defines and topdir for you.
%global debug_package %{nil}
%global _binary_payload w9.gzdio

%if ! %{defined ktx_version}
%global ktx_version 2.4.0
%endif
%if ! %{defined ktx_binary}
%global ktx_binary %{_sourcedir}/ktx
%endif
%if ! %{defined ktx_root}
%global ktx_root %{_sourcedir}/root
%endif

Name:           ktx
Version:        %{ktx_version}
Release:        1%{?dist}
Summary:        RAPTOR (ktx) - local AI cockpit for llama.cpp
License:        Apache-2.0
URL:            https://github.com/OWNER/kinetrex-super
BuildArch:      x86_64
Requires:       glibc
Conflicts:      kinetrex-super
Provides:       kinetrex-super = %{version}-%{release}

%description
RAPTOR is a cross-platform local AI cockpit and tooling layer for llama.cpp:
fit planner with measured benchmarks, RAM tools, doctor, managed llama-server,
terminal chat (KineT-rex TUI), web dashboard with a local JSON API, a model
catalog with resumable, SHA-256 verified downloads, a self-learning harness
and an optional LoRA fine-tuning layer (separate trainer venv, eval gate,
`--lora`).

%install
install -Dm755 "%{ktx_binary}" "%{buildroot}%{_bindir}/ktx"
install -Dm644 "%{ktx_root}/packaging/man/ktx.1" "%{buildroot}%{_mandir}/man1/ktx.1"
install -Dm644 "%{ktx_root}/packaging/completions/ktx.bash" "%{buildroot}%{_datadir}/bash-completion/completions/ktx"
install -Dm644 "%{ktx_root}/packaging/completions/ktx.zsh" "%{buildroot}%{_datadir}/zsh/site-functions/_ktx"
install -Dm644 "%{ktx_root}/packaging/completions/ktx.fish" "%{buildroot}%{_datadir}/fish/vendor_completions.d/ktx.fish"
install -Dm644 "%{ktx_root}/packaging/linux/kinetrex-super.service" "%{buildroot}%{_usr}/lib/systemd/user/kinetrex-super.service"
install -Dm644 "%{ktx_root}/LICENSE" "%{buildroot}%{_datadir}/licenses/ktx/LICENSE"
install -Dm644 "%{ktx_root}/packaging/LICENSE-BINARY.txt" "%{buildroot}%{_datadir}/licenses/ktx/LICENSE-BINARY.txt"
install -Dm644 "%{ktx_root}/packaging/THIRD_PARTY_NOTICES.md" "%{buildroot}%{_datadir}/licenses/ktx/THIRD_PARTY_NOTICES.md"

%files
%{_bindir}/ktx
%{_mandir}/man1/ktx.1*
%{_datadir}/bash-completion/completions/ktx
%{_datadir}/zsh/site-functions/_ktx
%{_datadir}/fish/vendor_completions.d/ktx.fish
%{_usr}/lib/systemd/user/kinetrex-super.service
%{_datadir}/licenses/ktx/LICENSE
%{_datadir}/licenses/ktx/LICENSE-BINARY.txt
%{_datadir}/licenses/ktx/THIRD_PARTY_NOTICES.md

%changelog
* Fri Dec 25 2026 RAPTOR (ktx) contributors - 2.4.0-1
- 2.4.0: RAPTOR rebrand - new name, tagline and original 8-bit pixel flaming
  skull mascot (24x28 big sprite + 12x15 mini) in ktx/brand.py with SVG
  favicon, dashboard/report branding, `/api/brand`, Windows exe icon and
  regenerated brand assets under branding/.
* Fri Dec 25 2026 KineT-rex Super contributors - 2.3.0-1
- 2.3.0: optional LoRA fine-tuning layer (`ktx train`, `ktx learn export`,
  PEFT QLoRA trainer in a separate optional venv, heuristic eval gate,
  GGUF conversion, llama-server `--lora` auto-attach, `train` config block,
  report + dashboard `/api/train` exposure).
- 2.2.0: self-learning harness (`ktx learn`, `ktx run` scoring, draft → refined
  final enhancement, reflection lessons, versioned playbook with before/after
  diffs, undo/revert/reset/train, playbook injection, smart-rate task journal,
  `learn` config block, report + dashboard /api/learn exposure).
* Fri Dec 25 2026 KineT-rex Super contributors - 2.1.0-1
- 2.1.0: upstream parity (chat/serve/pull/models/doctor --disk/RAM clean on
  launch) plus measured benchmarks, disk speed probe, verify/dedupe/gc/space,
  one-shot run, report and Linux packaging.
