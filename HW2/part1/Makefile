CXX := g++
CXXFLAGS := -Ofast -std=c++17 -mavx2 -mfma -pthread -march=x86-64-v3 -mtune=haswell

ifneq ($(VECTOR_WIDTH),)
	CXXFLAGS += -DVECTOR_WIDTH=$(VECTOR_WIDTH)
endif

all: pi

pi: pi.cpp
	$(CXX) $(CXXFLAGS) pi.cpp -o pi.out 

clean:
	$(RM) *.o *.s pi.out *~
