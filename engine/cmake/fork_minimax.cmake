# Fork-owned: the MiniMax-M3.1-Flash engine (src/minimax).  Included from strata_gpu_engine.cmake where the block
# used to be; upstream never touches this file, so pulling upstream never conflicts here.  The terminal-side seam
# is terminal/strata_control/fork_m3.py.
#
# `strata` switches to the M3 path for a minimax-m3 model (the family switch at the top of its main) and strata-m3
# wraps it on its own.  A CPU forward to start (the CUDA kernels - projections through native_mmvq, the expert GEMV,
# the MSA attention - are the next increment); it links the Strata quant layer for the GGUF dequant.
add_library(strata_minimax STATIC src/minimax/m3_engine.cu)
target_include_directories(strata_minimax PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_strata_gpu_include_directories})
target_link_libraries(strata_minimax PRIVATE $<TARGET_NAME_IF_EXISTS:strata_quant> strata_kernels strata_warnings ${_strata_gpu_runtime_target})
add_executable(strata-m3 src/minimax/m3_main.cpp)
strata_utf8_manifest(strata-m3)
target_link_libraries(strata-m3 PRIVATE strata_minimax ${_strata_gpu_runtime_target})
target_link_libraries(strata PRIVATE strata_minimax)
target_compile_definitions(strata PRIVATE STRATA_HAVE_MINIMAX=1)