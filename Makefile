# Cross-platform release builds for the restockfish CLI.
#
# macOS builds use the native toolchain (requires a macOS host + Xcode CLT).
# Linux and Windows builds use cargo-zigbuild (zig as the cross linker).
# Run `make setup` once to install the required rustup targets and tools.
#
# Artifacts are written to $(DIST)/. Every binary embeds the default NNUE network,
# which `make net` downloads (all build targets do so first if it is missing).

BIN     := restockfish
DIST    := dist
PROFILE := release

MAC_ARM     := aarch64-apple-darwin
MAC_X86     := x86_64-apple-darwin
LINUX_X86   := x86_64-unknown-linux-musl
LINUX_ARM   := aarch64-unknown-linux-musl
WINDOWS_X86 := x86_64-pc-windows-gnu

TARGETS := $(MAC_ARM) $(MAC_X86) $(LINUX_X86) $(LINUX_ARM) $(WINDOWS_X86)

# Default NNUE network: its name is `nn-` + the first 12 hex digits of its SHA-256.
NET     := nn-1a298aa575a0.nnue
NET_URL := https://tests.stockfishchess.org/api/nn/$(NET)

# Syzygy 3-4-5-man tablebases (290 files, ~1 GB), from the Lichess mirror.
SYZYGY_DIR ?= syzygy
SYZYGY_URL := https://tablebase.lichess.ovh/tables/standard

CARGO     ?= cargo
ZIGBUILD  ?= $(CARGO) zigbuild

out = target/$(1)/$(PROFILE)/$(BIN)$(2)

.PHONY: all build macos linux windows net syzygy setup clean help \
        $(MAC_ARM) $(MAC_X86) $(LINUX_X86) $(LINUX_ARM) $(WINDOWS_X86)

all: macos linux windows ## Build CLI binaries for macOS, Linux and Windows

help: ## List targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

build: | $(NET) ## Native build for the host platform
	$(CARGO) build --profile $(PROFILE)

$(DIST):
	mkdir -p $(DIST)

# ---- macOS (universal binary: arm64 + x86_64) -------------------------------

macos: $(MAC_ARM) $(MAC_X86) | $(DIST) ## Universal macOS binary
	lipo -create -output $(DIST)/$(BIN)-macos-universal \
		$(call out,$(MAC_ARM)) $(call out,$(MAC_X86))
	cp $(call out,$(MAC_ARM)) $(DIST)/$(BIN)-macos-arm64
	cp $(call out,$(MAC_X86)) $(DIST)/$(BIN)-macos-x86_64

$(MAC_ARM) $(MAC_X86): | $(NET)
	$(CARGO) build --profile $(PROFILE) --target $@

# ---- Linux (static musl binaries) ------------------------------------------

linux: $(LINUX_X86) $(LINUX_ARM) | $(DIST) ## Static Linux binaries (x86_64, arm64)
	cp $(call out,$(LINUX_X86)) $(DIST)/$(BIN)-linux-x86_64
	cp $(call out,$(LINUX_ARM)) $(DIST)/$(BIN)-linux-arm64

$(LINUX_X86) $(LINUX_ARM): | $(NET)
	$(ZIGBUILD) --profile $(PROFILE) --target $@

# ---- Windows ---------------------------------------------------------------

windows: $(WINDOWS_X86) | $(DIST) ## Windows x86_64 .exe
	cp $(call out,$(WINDOWS_X86),.exe) $(DIST)/$(BIN)-windows-x86_64.exe

$(WINDOWS_X86): | $(NET)
	$(ZIGBUILD) --profile $(PROFILE) --target $@

# ---- Tooling ---------------------------------------------------------------

net: | $(NET) ## Download the default NNUE network (embedded in every binary)

# Downloaded under a temporary name, then checked against the SHA-256 prefix in its
# name. The fresh file also makes cargo re-run build.rs, which embeds it.
$(NET):
	curl -fL --retry 3 -o $(NET).part $(NET_URL)
	@hash=$$(shasum -a 256 $(NET).part | cut -c1-12); \
	if [ "nn-$$hash.nnue" != "$(NET)" ]; then \
		echo "error: downloaded network has SHA-256 prefix $$hash, expected $(NET)"; \
		rm -f $(NET).part; exit 1; \
	fi
	mv $(NET).part $(NET)

setup: ## Install rustup targets, zig and cargo-zigbuild
	rustup target add $(TARGETS)
	@command -v zig >/dev/null || brew install zig
	@command -v cargo-zigbuild >/dev/null || $(CARGO) install --locked cargo-zigbuild

# Resumable: files already present are skipped, and partial downloads (.part) are
# only renamed when complete. Every file present is then checked against the
# mirror's published SHA-256 list. To redownload everything, delete the folder first.
syzygy: ## Download the 3-4-5-man Syzygy tablebases into $(SYZYGY_DIR) (SYZYGY_DIR=path to change)
	mkdir -p "$(SYZYGY_DIR)"
	@for set in 3-4-5-wdl 3-4-5-dtz; do \
		curl -fsS "$(SYZYGY_URL)/$$set/" | grep -o 'href="[^"]*\.rtb[wz]"' | sed 's/href="//; s/"$$//' | \
		while read -r f; do \
			[ -f "$(SYZYGY_DIR)/$$f" ] && continue; \
			echo "  $$set/$$f"; \
			curl -fsS --retry 3 -o "$(SYZYGY_DIR)/$$f.part" "$(SYZYGY_URL)/$$set/$$f" \
				&& mv "$(SYZYGY_DIR)/$$f.part" "$(SYZYGY_DIR)/$$f" || exit 1; \
		done || exit 1; \
	done
	@curl -fsS "$(SYZYGY_URL)/sha256" | grep -E '\.rtb[wz]$$' > "$(SYZYGY_DIR)/.sha256.tmp"
	@cd "$(SYZYGY_DIR)" && shasum -a 256 -c --quiet --ignore-missing .sha256.tmp \
		&& echo "Syzygy: $$(ls *.rtbw | wc -l | tr -d ' ') WDL and $$(ls *.rtbz | wc -l | tr -d ' ') DTZ files verified in $(SYZYGY_DIR)"; \
		status=$$?; rm -f .sha256.tmp; exit $$status

clean: ## Remove build outputs
	$(CARGO) clean
	rm -rf $(DIST)
