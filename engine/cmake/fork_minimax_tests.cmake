# Fork-owned: the MiniMax-M3.1-Flash engine's tests.  Included from CMakeLists.txt where the block used to be;
# upstream never touches this file, so pulling upstream never conflicts here.  Synthetic tests: no model, no GPU.

# the routed experts: the sigmoid router with its selection bias, the normalise-and-scale, the
# top-k tie rule and swiglu_oai, against a double reference
add_executable(m3_moe_test tests/minimax/moe_test.cpp)
target_include_directories(m3_moe_test PRIVATE include)
add_test(NAME m3_moe_test COMMAND m3_moe_test)

# the sparse attention: the indexer's max-of-block score, the +1e30 local force, the holes in a
# paged cache and the top-k over blocks, against a reference
add_executable(m3_indexer_test tests/minimax/indexer_test.cpp)
target_include_directories(m3_indexer_test PRIVATE include)
add_test(NAME m3_indexer_test COMMAND m3_indexer_test)

# one M3 decoder layer's recipe - rms, partial RoPE, QK-norm order, GQA causal attention, dense swiglu FFN -
# against numbers worked out by hand
add_executable(m3_forward_test tests/minimax/forward_test.cpp)
target_include_directories(m3_forward_test PRIVATE include)
add_test(NAME m3_forward_test COMMAND m3_forward_test)