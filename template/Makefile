# `make` lists the commands. MODEL picks the model. The checks work without XRT, NPU programs or weights.
.DEFAULT_GOAL := help
export PYTHONDONTWRITEBYTECODE := 1
MODEL ?= flux1_schnell
SERVER := tools/server/vigenflow_ubuntu/vgf-serve
WEIGHT_TOOL := tools/weights/prepare_base.exe
BUILT_PROGRAMS := build/npu/$(MODEL)

.PHONY: help deps worker weights verify-programs server designs install-designs check-designs test test-weights
help:
	@printf '%s\n' 'VigenFlow: image generation on the NPU' '' \
	  'Models: MODEL=flux1_schnell (default), MODEL=flux2_klein_4B, MODEL=z_image_turbo' '' \
	  '  make deps               Download and build the tokenizer' \
	  '  make worker             Build models/$(MODEL)/run.exe' \
	  '  make weights            Download the converted weights' \
	  '  make verify-programs    Compare the installed NPU programs with the release' \
	  '  make server             Build the web server' '' \
	  '  make designs            Rebuild every NPU program of the model with Peano' \
	  '  make designs DESIGN=conv_512       Rebuild one' \
	  '  make install-designs    Use the rebuilt programs instead of the released ones' \
	  '  make check-designs      Check the NPU designs without a compiler' \
	  '  make test               Run the CPU tests'

deps:
	bash tools/build_tokenizers.sh

worker:
	$(MAKE) -C models/$(MODEL) host

weights: $(WEIGHT_TOOL)
	./$(WEIGHT_TOOL) --only "$(MODEL)"
$(WEIGHT_TOOL): tools/weights/build_ubuntu.sh $(wildcard tools/weights/src/*)
	bash tools/weights/build_ubuntu.sh

verify-programs:
	@sha256sum --quiet -c npu_designs/release/$(MODEL).sha256
	@echo 'The NPU files of $(MODEL) match the release'

server: $(SERVER)
$(SERVER): tools/server/build_ubuntu.sh $(wildcard tools/server/src/*)
	bash tools/server/build_ubuntu.sh

designs:
	python3 npu_designs/build.py $(DESIGN) --model $(MODEL) --jobs $(or $(JOBS),2)
install-designs:
	@test -d $(BUILT_PROGRAMS) || { echo 'Nothing to install. Run make designs MODEL=$(MODEL) first.' >&2; exit 1; }
	mkdir -p models/all_npu_files
	cp -r $(BUILT_PROGRAMS) models/all_npu_files/
	rm -r $(BUILT_PROGRAMS)
check-designs:
	python3 npu_designs/build.py --check
	python3 npu_designs/instructions/test_shortcut.py

test:
	bash tools/test_source.sh
test-weights: $(WEIGHT_TOOL)
	python3 tools/weights/tests/test_prepare_base.py ./$(WEIGHT_TOOL)
