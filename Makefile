CXXFLAGS = -O3 -Wall -std=c++17 -fobjc-arc
FRAMEWORKS = -framework Foundation -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Metal -framework VideoToolbox

denoise: denoise.mm denoise.metal
	clang++ $(CXXFLAGS) denoise.mm $(FRAMEWORKS) -o $@

.PHONY: test
test: denoise
	sh smoke.sh
