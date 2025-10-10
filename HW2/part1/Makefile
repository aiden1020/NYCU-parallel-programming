CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -pthread

ifneq ($(VECTOR_WIDTH),)
	CXXFLAGS += -DVECTOR_WIDTH=$(VECTOR_WIDTH)
endif

all: pi

pi: pi.cpp
	$(CXX) $(CXXFLAGS) pi.cpp -o pi.out 

clean:
	$(RM) *.o *.s pi.out *~
