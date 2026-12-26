# rpmbuild spec for raptor (RAPTOR - local AI cockpit) - built from the PyInstaller binary.
#
#   rpmbuild --define "raptor_version 2.4.0" --define "raptor_binary /abs/path/dist/raptor" -bb packaging/linux/raptor.spec
#
# packaging/linux/build-packages.sh fills the defines and topdir for you.
%global debug_package %{nil}
%global _binary_payload w9.gzdio

%if ! %{defined raptor_version}
%global raptor_version 2.10.0
%endif
%if ! %{defined raptor_binary}
%global raptor_binary %{_sourcedir}/raptor
%endif
%if ! %{defined raptor_root}
%global raptor_root %{_sourcedir}/root
%endif

Name:           raptor
Version:        %{raptor_version}
Release:        1%{?dist}
Summary:        RAPTOR (raptor) - local AI cockpit for llama.cpp
License:        Apache-2.0
URL:            https://github.com/OWNER/raptor
BuildArch:      x86_64
Requires:       glibc
Conflicts:      raptor
Provides:       raptor = %{version}-%{release}

%description
RAPTOR is a cross-platform local AI cockpit and tooling layer for llama.cpp:
fit planner with measured benchmarks, RAM tools, doctor, managed llama-server,
terminal chat (KineT-rex TUI), web dashboard with a local JSON API, a model
catalog with resumable, SHA-256 verified downloads, a self-learning harness
and an optional LoRA fine-tuning layer (separate trainer venv, eval gate,
`--lora`).

%install
install -Dm755 "%{raptor_binary}" "%{buildroot}%{_bindir}/raptor"
install -Dm644 "%{raptor_root}/packaging/man/raptor.1" "%{buildroot}%{_mandir}/man1/raptor.1"
install -Dm644 "%{raptor_root}/packaging/completions/raptor.bash" "%{buildroot}%{_datadir}/bash-completion/completions/raptor"
install -Dm644 "%{raptor_root}/packaging/completions/raptor.zsh" "%{buildroot}%{_datadir}/zsh/site-functions/_raptor"
install -Dm644 "%{raptor_root}/packaging/completions/raptor.fish" "%{buildroot}%{_datadir}/fish/vendor_completions.d/raptor.fish"
install -Dm644 "%{raptor_root}/packaging/linux/raptor.service" "%{buildroot}%{_usr}/lib/systemd/user/raptor.service"
install -d "%{buildroot}%{_datadir}/applications"
cat <<'EOF' > "%{buildroot}%{_datadir}/applications/raptor.desktop"
[Desktop Entry]
Name=RAPTOR
Comment=Local AI Cockpit for llama.cpp
Exec=raptor app
Icon=raptor
Terminal=false
Type=Application
Categories=Development;Utility;
EOF
if [ -f "%{raptor_root}/branding/raptor-icon.png" ]; then
  install -Dm644 "%{raptor_root}/branding/raptor-icon.png" "%{buildroot}%{_datadir}/icons/hicolor/256x256/apps/raptor.png"
fi
install -Dm644 "%{raptor_root}/LICENSE" "%{buildroot}%{_datadir}/licenses/raptor/LICENSE"
install -Dm644 "%{raptor_root}/packaging/LICENSE-BINARY.txt" "%{buildroot}%{_datadir}/licenses/raptor/LICENSE-BINARY.txt"
install -Dm644 "%{raptor_root}/packaging/THIRD_PARTY_NOTICES.md" "%{buildroot}%{_datadir}/licenses/raptor/THIRD_PARTY_NOTICES.md"

%files
%{_bindir}/raptor
%{_mandir}/man1/raptor.1*
%{_datadir}/bash-completion/completions/raptor
%{_datadir}/zsh/site-functions/_raptor
%{_datadir}/fish/vendor_completions.d/raptor.fish
%{_usr}/lib/systemd/user/raptor.service
%{_datadir}/applications/raptor.desktop
%{_datadir}/icons/hicolor/256x256/apps/raptor.png
%{_datadir}/licenses/raptor/LICENSE
%{_datadir}/licenses/raptor/LICENSE-BINARY.txt
%{_datadir}/licenses/raptor/THIRD_PARTY_NOTICES.md

%changelog
* Fri Dec 25 2026 RAPTOR (raptor) contributors - 2.4.0-1
- 2.4.0: RAPTOR rebrand - new name, tagline and original 8-bit pixel flaming
  skull mascot (24x28 big sprite + 12x15 mini) in raptor/brand.py with SVG
  favicon, dashboard/report branding, `/api/brand`, Windows exe icon and
  regenerated brand assets under branding/.
* Fri Dec 25 2026 KineT-rex Super contributors - 2.3.0-1
- 2.3.0: optional LoRA fine-tuning layer (`raptor train`, `raptor learn export`,
  PEFT QLoRA trainer in a separate optional venv, heuristic eval gate,
  GGUF conversion, llama-server `--lora` auto-attach, `train` config block,
  report + dashboard `/api/train` exposure).
- 2.2.0: self-learning harness (`raptor learn`, `raptor run` scoring, draft → refined
  final enhancement, reflection lessons, versioned playbook with before/after
  diffs, undo/revert/reset/train, playbook injection, smart-rate task journal,
  `learn` config block, report + dashboard /api/learn exposure).
* Fri Dec 25 2026 KineT-rex Super contributors - 2.1.0-1
- 2.1.0: upstream parity (chat/serve/pull/models/doctor --disk/RAM clean on
  launch) plus measured benchmarks, disk speed probe, verify/dedupe/gc/space,
  one-shot run, report and Linux packaging.
