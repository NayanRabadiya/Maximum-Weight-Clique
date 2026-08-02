CXX = mpic++
CXXFLAGS = -O3 -std=c++17
TARGET = main

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

clean:
	rm -f $(TARGET)
