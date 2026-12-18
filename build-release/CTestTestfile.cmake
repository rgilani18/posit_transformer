# CMake generated Testfile for 
# Source directory: D:/trans_posit
# Build directory: D:/trans_posit/build-release
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(tensor_operations "D:/trans_posit/build-release/tensor_test.exe")
set_tests_properties(tensor_operations PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "D:/trans_posit/build-release/tensor_test.exe" _BACKTRACE_TRIPLES "D:/trans_posit/CMakeLists.txt;73;add_test;D:/trans_posit/CMakeLists.txt;0;")
add_test(posit16_linear_tiling "D:/trans_posit/build-release/posit16_linear_tiling_test.exe")
set_tests_properties(posit16_linear_tiling PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "D:/trans_posit/build-release/posit16_linear_tiling_test.exe" _BACKTRACE_TRIPLES "D:/trans_posit/CMakeLists.txt;87;add_test;D:/trans_posit/CMakeLists.txt;0;")
add_test(posit16_quire_smoke "D:/trans_posit/build-release/posit16_quire_smoke_test.exe")
set_tests_properties(posit16_quire_smoke PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "D:/trans_posit/build-release/posit16_quire_smoke_test.exe" _BACKTRACE_TRIPLES "D:/trans_posit/CMakeLists.txt;101;add_test;D:/trans_posit/CMakeLists.txt;0;")
add_test(optimization_equivalence "D:/trans_posit/build-release/optimization_equivalence_test.exe")
set_tests_properties(optimization_equivalence PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "D:/trans_posit/build-release/optimization_equivalence_test.exe" _BACKTRACE_TRIPLES "D:/trans_posit/CMakeLists.txt;115;add_test;D:/trans_posit/CMakeLists.txt;0;")
