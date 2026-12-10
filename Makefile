.PHONY: build test audit run clean bundle

CARGO := $(shell command -v cargo || echo /opt/homebrew/bin/cargo)

require-cargo:
	@test -x "$(CARGO)" || (echo 'Install Rust via rustup or Homebrew: brew install rust' >&2; exit 1)

# --- Rust + wgpu + egui cross-platform targets ---

build: require-cargo
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		./Scripts/bundle-macos-rust.sh; \
	else \
		"$(CARGO)" build --release --locked -p myekraken-app; \
	fi

bundle: require-cargo
	./Scripts/bundle-macos-rust.sh

test: require-cargo
	"$(CARGO)" test --workspace --locked

audit: require-cargo
	python3 ./Scripts/audit-crates.py
	@if command -v cargo-audit >/dev/null 2>&1; then \
		"$(CARGO)" audit; \
	else \
		echo "Note: cargo-audit not installed (install with: cargo install cargo-audit --locked)"; \
	fi
	@if command -v cargo-deny >/dev/null 2>&1; then \
		"$(CARGO)" deny check; \
	else \
		echo "Note: cargo-deny not installed (install with: cargo install cargo-deny --locked)"; \
	fi

run: build
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		open build/MyeKraken.app; \
	else \
		./target/release/myekraken; \
	fi

clean: require-cargo
	"$(CARGO)" clean
	rm -rf build/MyeKraken.app
