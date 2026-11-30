#!/bin/sh
# Triton-Ascend 3.2 appends C++17 after ATen 2.14 requires C++20.
exec g++ "$@" -std=c++20
