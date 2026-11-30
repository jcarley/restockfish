# Cross-platform release builds for the restockfish CLI.
#
# macOS builds use the native toolchain (requires a macOS host + Xcode CLT).
# Linux and Windows builds use cargo-zigbuild (zig as the cross linker).
# Run `make setup` once to install the required rustup targets and tools.
#
# Artifacts are written to $(DIST)/.

BIN     := restockfish
DIST    := dist
PROFILE := release

MAC_ARM     := aarch64-apple-darwin
MAC_X86     := x86_64-apple-darwin
LINUX_X86   := x86_64-unknown-linux-musl
LINUX_ARM   := aarch64-unknown-linux-musl
WINDOWS_X86 := x86_64-pc-windows-gnu

TARGETS := $(MAC_ARM) $(MAC_X86) $(LINUX_X86) $(LINUX_ARM) $(WINDOWS_X86)

CARGO     ?= cargo
ZIGBUILD  ?= $(CARGO) zigbuild

out = target/$(1)/$(PROFILE)/$(BIN)$(2)

.PHONY: all build macos linux windows setup clean help \
        $(MAC_ARM) $(MAC_X86) $(LINUX_X86) $(LINUX_ARM) $(WINDOWS_X86)

all: macos linux windows ## Build CLI binaries for macOS, Linux and Windows

help: ## List targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

build: ## Native build for the host platform
	$(CARGO) build --profile $(PROFILE)

$(DIST):
	mkdir -p $(DIST)

# ---- macOS (universal binary: arm64 + x86_64) -------------------------------

macos: $(MAC_ARM) $(MAC_X86) | $(DIST) ## Universal macOS binary
	lipo -create -output $(DIST)/$(BIN)-macos-universal \
		$(call out,$(MAC_ARM)) $(call out,$(MAC_X86))
	cp $(call out,$(MAC_ARM)) $(DIST)/$(BIN)-macos-arm64
	cp $(call out,$(MAC_X86)) $(DIST)/$(BIN)-macos-x86_64

$(MAC_ARM) $(MAC_X86):
	$(CARGO) build --profile $(PROFILE) --target $@

# ---- Linux (static musl binaries) ------------------------------------------

linux: $(LINUX_X86) $(LINUX_ARM) | $(DIST) ## Static Linux binaries (x86_64, arm64)
	cp $(call out,$(LINUX_X86)) $(DIST)/$(BIN)-linux-x86_64
	cp $(call out,$(LINUX_ARM)) $(DIST)/$(BIN)-linux-arm64

$(LINUX_X86) $(LINUX_ARM):
	$(ZIGBUILD) --profile $(PROFILE) --target $@

# ---- Windows ---------------------------------------------------------------

windows: $(WINDOWS_X86) | $(DIST) ## Windows x86_64 .exe
	cp $(call out,$(WINDOWS_X86),.exe) $(DIST)/$(BIN)-windows-x86_64.exe

$(WINDOWS_X86):
	$(ZIGBUILD) --profile $(PROFILE) --target $@

# ---- Tooling ---------------------------------------------------------------

setup: ## Install rustup targets, zig and cargo-zigbuild
	rustup target add $(TARGETS)
	@command -v zig >/dev/null || brew install zig
	@command -v cargo-zigbuild >/dev/null || $(CARGO) install --locked cargo-zigbuild

clean: ## Remove build outputs
	$(CARGO) clean
	rm -rf $(DIST)
