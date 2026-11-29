CXX = g++

CXXFLAGS = -O3 -march=native -std=c++17 -Wall -Wextra -fopenmp

DTRACE = -DBFS_ADAPTIVE_TRACE

SRC = src/main.cpp \
      src/graph.cpp \
      src/bfs_sequential.cpp \
      src/bfs_parallel.cpp

SRC_TRACE = src/main_trace.cpp \
      src/graph.cpp \
      src/bfs_sequential.cpp \
      src/bfs_parallel.cpp

TARGET = parallel_bfs

TARGET_TRACE = parallel_bfs_trace

all: $(TARGET) $(TARGET_TRACE)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

$(TARGET_TRACE): $(SRC_TRACE)
	$(CXX) $(CXXFLAGS) $(DTRACE) $(SRC_TRACE) -o $(TARGET_TRACE)

clean:
	rm -f $(TARGET)
	rm -f $(TARGET_TRACE)

.PHONY: all clean

