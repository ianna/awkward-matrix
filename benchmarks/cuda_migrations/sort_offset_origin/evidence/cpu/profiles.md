# Separate CPU host profiles

100 warmed calls per case; instrumented exclusive and cumulative microseconds per call. Nested cumulative times overlap and must not be summed. Native sorting appears within ctypes kernel dispatch.

## public-sort-32-8-origin0

| Variant | Function | Calls/op | Self µs/op | Inclusive µs/op |
| --- | --- | ---: | ---: | ---: |
| main | ~:0:<built-in method builtins.isinstance> | 70.00 | 5.255 | 8.132 |
| main | numpyarray.py:1202:_sort_next | 1.00 | 3.693 | 19.020 |
| main | index.py:232:__getitem__ | 5.00 | 3.274 | 11.962 |
| main | array_module.py:866:is_own_array | 11.00 | 3.117 | 8.417 |
| main | _kernels.py:90:__call__ | 1.00 | 2.630 | 10.756 |
| main | _kernels.py:105:_pointer_of | 3.00 | 2.501 | 5.105 |
| main | listoffsetarray.py:987:_sort_next | 1.00 | 2.254 | 44.196 |
| main | index.py:47:__init__ | 3.00 | 2.116 | 4.836 |
| candidate | ~:0:<built-in method builtins.isinstance> | 70.00 | 5.361 | 8.686 |
| candidate | numpyarray.py:1202:_sort_next | 1.00 | 3.580 | 19.354 |
| candidate | index.py:232:__getitem__ | 5.00 | 3.399 | 12.291 |
| candidate | _kernels.py:105:_pointer_of | 3.00 | 2.759 | 5.021 |
| candidate | _kernels.py:90:__call__ | 1.00 | 2.732 | 10.950 |
| candidate | array_module.py:866:is_own_array | 11.00 | 2.724 | 8.191 |
| candidate | index.py:47:__init__ | 3.00 | 2.343 | 5.275 |
| candidate | listoffsetarray.py:987:_sort_next | 1.00 | 2.288 | 45.408 |

## kernel-sort-32-8-origin0

| Variant | Function | Calls/op | Self µs/op | Inclusive µs/op |
| --- | --- | ---: | ---: | ---: |
| main | _kernels.py:90:__call__ | 1.00 | 2.103 | 8.170 |
| main | _kernels.py:105:_pointer_of | 3.00 | 1.806 | 3.622 |
| main | ~:0:<built-in method builtins.isinstance> | 10.00 | 0.671 | 0.671 |
| main | array_like.py:168:<genexpr> | 8.00 | 0.650 | 1.123 |
| main | _kernels.py:97:<genexpr> | 8.00 | 0.646 | 4.269 |
| main | array_module.py:866:is_own_array | 3.00 | 0.621 | 1.242 |
| main | array_like.py:149:maybe_materialize | 1.00 | 0.578 | 1.701 |
| main | bench.py:27:raw | 1.00 | 0.520 | 8.948 |
| candidate | _kernels.py:90:__call__ | 1.00 | 1.922 | 7.645 |
| candidate | _kernels.py:105:_pointer_of | 3.00 | 1.647 | 3.337 |
| candidate | array_like.py:168:<genexpr> | 8.00 | 0.714 | 1.165 |
| candidate | ~:0:<built-in method builtins.isinstance> | 10.00 | 0.643 | 0.643 |
| candidate | _kernels.py:97:<genexpr> | 8.00 | 0.597 | 3.934 |
| candidate | array_module.py:866:is_own_array | 3.00 | 0.555 | 1.150 |
| candidate | array_like.py:149:maybe_materialize | 1.00 | 0.538 | 1.703 |
| candidate | bench.py:27:raw | 1.00 | 0.422 | 8.301 |

## public-sort-32-4096-origin0

| Variant | Function | Calls/op | Self µs/op | Inclusive µs/op |
| --- | --- | ---: | ---: | ---: |
| main | _kernels.py:90:__call__ | 1.00 | 3964.221 | 3976.080 |
| main | numpyarray.py:1202:_sort_next | 1.00 | 10.046 | 3999.642 |
| main | ~:0:<built-in method builtins.isinstance> | 70.00 | 7.830 | 13.255 |
| main | index.py:232:__getitem__ | 5.00 | 6.315 | 19.065 |
| main | listoffsetarray.py:116:__init__ | 1.00 | 5.035 | 8.170 |
| main | _kernels.py:105:_pointer_of | 3.00 | 4.765 | 8.146 |
| main | listoffsetarray.py:987:_sort_next | 1.00 | 4.760 | 4044.543 |
| main | _dispatch.py:37:dispatch | 1.00 | 4.591 | 4109.011 |
| candidate | _kernels.py:90:__call__ | 1.00 | 4010.373 | 4022.680 |
| candidate | numpyarray.py:1202:_sort_next | 1.00 | 11.682 | 4048.999 |
| candidate | ~:0:<built-in method builtins.isinstance> | 70.00 | 8.171 | 13.797 |
| candidate | index.py:232:__getitem__ | 5.00 | 6.707 | 19.863 |
| candidate | listoffsetarray.py:116:__init__ | 1.00 | 5.495 | 8.883 |
| candidate | _kernels.py:105:_pointer_of | 3.00 | 5.180 | 8.636 |
| candidate | listoffsetarray.py:987:_sort_next | 1.00 | 5.111 | 4096.154 |
| candidate | _dispatch.py:37:dispatch | 1.00 | 5.097 | 4165.398 |

## public-is_unique-small-origin2

| Variant | Function | Calls/op | Self µs/op | Inclusive µs/op |
| --- | --- | ---: | ---: | ---: |
| candidate | numpyarray.py:831:_unique | 1.00 | 8.797 | 46.902 |
| candidate | _kernels.py:105:_pointer_of | 9.00 | 6.176 | 12.024 |
| candidate | _kernels.py:90:__call__ | 3.00 | 4.716 | 23.187 |
| candidate | ~:0:<built-in method builtins.isinstance> | 67.00 | 4.109 | 4.109 |
| candidate | index.py:47:__init__ | 6.00 | 3.716 | 8.063 |
| candidate | array_module.py:866:is_own_array | 15.00 | 3.570 | 8.794 |
| candidate | index.py:232:__getitem__ | 4.00 | 2.693 | 9.348 |
| candidate | array_like.py:149:maybe_materialize | 4.00 | 1.972 | 4.891 |
