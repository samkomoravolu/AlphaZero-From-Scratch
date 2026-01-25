# Compiler
CXX = g++

# Compiler flags
CXXFLAGS = -Wall -std=c++17 -Iinclude -fopenmp

# Directories
SRC_DIR = src
BIN_DIR = bin

# Source files (use forward slashes for wildcard)
SRCS = $(wildcard $(SRC_DIR)/*.cpp)

# Object files for release
OBJS = $(SRCS:$(SRC_DIR)/*.cpp=$(BIN_DIR)\*.o)

# Object files for debug
DEBUG_OBJS = $(SRCS:$(SRC_DIR)/*.cpp=$(BIN_DIR)\*_debug.o)

# Executable names
TARGET = $(BIN_DIR)\driver.exe
DEBUG_TARGET = $(BIN_DIR)\driver_debug.exe

# Default rule (release build)
all: $(TARGET)

# Rule to build the release executable
$(TARGET): $(OBJS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS)

# Rule to build the debug executable
debug: $(DEBUG_TARGET)

$(DEBUG_TARGET): $(DEBUG_OBJS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -g -o $@ $(DEBUG_OBJS)

# Rule to compile source files into object files (release)
$(BIN_DIR)\*.o: $(SRC_DIR)/*.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Rule to compile source files into object files (debug)
$(BIN_DIR)\*_debug.o: $(SRC_DIR)/*.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -g -c $< -o $@

# Create the bin directory if it doesn't exist
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Clean up generated files (only if they exist)
clean:
	@if exist $(BIN_DIR)\*.o del /Q $(BIN_DIR)\*.o
	@if exist $(TARGET) del /Q $(TARGET)
	@if exist $(DEBUG_TARGET) del /Q $(DEBUG_TARGET)

# Phony targets
.PHONY: all debug clean
