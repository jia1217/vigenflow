# Build rules for one model worker. models/<name>/Makefile includes this file, and `make host`
# there compiles its src/*.cpp and the shared models/common/src/*.cpp into run.exe. A header is
# taken from the model's include/ first, then from models/common/include/.
#   TOKENIZER_DIR  tokenizers-cpp build (default third_party/tokenizers-cpp, from `make deps`)
#   XRT_DIR        XRT install (default /opt/xilinx/xrt)
MODEL_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
ROOT_DIR  := $(realpath $(dir $(lastword $(MAKEFILE_LIST)))/..)

# A recursive make must share the parent's jobserver.
ifeq ($(MAKELEVEL),0)
    ifeq ($(filter -j% --jobs%,$(MAKEFLAGS)),)
        MAKEFLAGS += -j8
    endif
endif

COMMON_DIR := $(ROOT_DIR)/models/common

CXX := g++-13
VERBOSE := 0
XRT_DIR ?= /opt/xilinx/xrt
TOKENIZER_DIR ?= $(ROOT_DIR)/third_party/tokenizers-cpp

# Changing the floating-point flags changes the last bits of the CPU math, and the image.
CXXFLAGS += -c -std=c++23 -ggdb -MMD -MP -DVERBOSE=$(VERBOSE) -Dlinux_platform \
            -O3 -march=native -ffast-math -mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mfma -fopenmp \
            -ffile-prefix-map=$(ROOT_DIR)/= \
            -I$(MODEL_DIR)/include -I$(COMMON_DIR)/include -I$(ROOT_DIR) -I/usr/local/include -I$(TOKENIZER_DIR)/include \
            -I$(XRT_DIR)/include -I$(XRT_DIR)/include/xrt -I/usr/include/boost
LDFLAGS  += -L$(TOKENIZER_DIR)/build -ltokenizers_cpp -ltokenizers_c -fopenmp -lm \
            -L$(XRT_DIR)/lib -Wl,-rpath,$(XRT_DIR)/lib -lxrt_coreutil \
            -lboost_program_options -lboost_filesystem -lz

SOURCES := $(wildcard src/*.cpp)
MODEL_OBJS := $(SOURCES:%.cpp=build/%.o)
COMMON_OBJS := $(patsubst $(COMMON_DIR)/src/%.cpp,build/common/%.o,$(wildcard $(COMMON_DIR)/src/*.cpp))
RUNTIME_OBJS := build/runtime/npu_utils.o build/runtime/npu_instr_utils.o
OBJS := $(MODEL_OBJS) $(COMMON_OBJS) $(RUNTIME_OBJS)

.PHONY: all host clean check-tokenizer
all: host
host: run.exe

run.exe: $(OBJS)
	$(CXX) -o "$@" $^ $(LDFLAGS)

$(MODEL_OBJS): build/%.o: %.cpp
$(COMMON_OBJS): build/common/%.o: $(COMMON_DIR)/src/%.cpp
$(RUNTIME_OBJS): build/runtime/%.o: $(ROOT_DIR)/runtime/%.cpp
$(OBJS): | check-tokenizer
	@mkdir -p "$(dir $@)"
	$(CXX) $(CXXFLAGS) -o "$@" "$<"

check-tokenizer:
	@test -s "$(TOKENIZER_DIR)/include/tokenizers_cpp.h" && \
	  test -s "$(TOKENIZER_DIR)/build/libtokenizers_cpp.a" && \
	  test -s "$(TOKENIZER_DIR)/build/libtokenizers_c.a" || \
	  { echo "Run make deps in the project folder or set TOKENIZER_DIR to an absolute build path." >&2; exit 1; }

clean:
	-@rm -rf build run.exe

# `make clean host` must not delete objects while the compile is writing them.
ifneq ($(filter clean,$(MAKECMDGOALS)),)
.NOTPARALLEL:
endif

-include $(OBJS:.o=.d)
