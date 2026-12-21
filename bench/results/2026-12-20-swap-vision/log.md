== plain, level 6
  text turn 1      reused     0  read  6157   25.9 s  'OK.'
  text turn 2      reused  6159  read    19    0.8 s  'The function `llama_adapter_cvec::tensor_for`'
  text turn 3      reused  6174  read    22    0.7 s  '`llama_adapter_cvec::tensor_for`'
  image turn 1     reused  1738  read  4853   24.8 s  'OK.'
  image turn 2     reused  6593  read    24    0.9 s  'The image contains the text "KIWI42".\n\n'
  image turn 3     reused  6613  read   226    7.9 s  'PLUM 77.'
  slot swap: saved 6206 tokens, 548 MiB in 1840 ms
== swap, level 9
  text turn 1      reused     0  read  6157   24.3 s  'OK.'
    image request  reused     0  read   232    9.6 s  'A solid green square is displayed on a white '
  text turn 2      reused  6159  read    19    1.2 s  'The function `llama_adapter_cvec::tensor_for`'
    image request  reused     0  read   232    9.7 s  'A solid green square is displayed on a white '
  text turn 3      reused  6174  read    22    1.3 s  '`llama_adapter_cvec::tensor_for`'
  image turn 1     reused  1738  read  4853   26.5 s  'OK.'
    image request  reused     0  read   232   11.0 s  'A solid green square is displayed on a white '
  image turn 2     reused  6593  read    24    1.2 s  'The image contains the text "KIWI42".\n\n'
    image request  reused     0  read   232   11.9 s  'A solid green square is displayed on a white '
  image turn 3     reused  6613  read   226   11.7 s  'PLUM 77.'
  slot swap: saved 6159 tokens, 358 MiB in 665 ms
  slot swap: restored 6159 tokens in 299 ms
  slot swap: saved 6189 tokens, 548 MiB in 1098 ms
  slot swap: restored 6189 tokens in 441 ms
  slot swap: saved 6206 tokens, 548 MiB in 859 ms
  slot swap: saved 6593 tokens, 361 MiB in 540 ms
  slot swap: restored 6593 tokens in 290 ms
  slot swap: saved 6628 tokens, 551 MiB in 829 ms
  slot swap: restored 6628 tokens in 387 ms
== old, level 9
  text turn 1      reused     0  read  6157   29.1 s  'OK.'
    image request  reused     0  read   232   11.7 s  'A solid green square is displayed on a white '
  text turn 2      reused     0  read  6178   33.1 s  'The function `llama_adapter_cvec::tensor_for`'
    image request  reused     0  read   232   13.3 s  'A solid green square is displayed on a white '
  text turn 3      reused     0  read  6196   32.9 s  '`llama_adapter_cvec::tensor_for`'
  image turn 1     reused  1738  read  4853   32.2 s  'OK.'
    image request  reused     0  read   232   12.0 s  'A solid green square is displayed on a white '
  image turn 2     reused     0  read  6617   45.3 s  'The image contains the word "KIWI" and the nu'
    image request  reused     0  read   232   14.1 s  'A solid green square is displayed on a white '
  image turn 3     reused     0  read  6839   67.8 s  'PLUM 77.'
text turn 1: logprobs IDENTICAL, reused 0 plain / 0 swap
text turn 2: logprobs IDENTICAL, reused 6159 plain / 6159 swap
text turn 3: logprobs IDENTICAL, reused 6174 plain / 6174 swap
image turn 1: logprobs IDENTICAL, reused 1738 plain / 1738 swap
image turn 2: logprobs IDENTICAL, reused 6593 plain / 6593 swap
image turn 3: logprobs IDENTICAL, reused 6613 plain / 6613 swap
PASS
