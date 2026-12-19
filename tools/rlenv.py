M = "multi -m -F 16; sop; fx -z; strash; resyn2"
POOL = {
    "a1": "strash; map -a",
    "a2": "strash; resyn2; map -a",
    "a3": "strash; compress2rs; compress2rs; map -a",
    "a4": "strash; resyn2; map",
    "a5": "strash; dc2; dch -f; map -a",
    "a6": "strash; balance; resyn2; dch; map",
    "a7": "strash; dc2; resyn2; dc2; compress2rs; dch -f; map -a",
    "b1": f"strash; {M}; map -a",
    "b2": f"strash; {M}; {M}; compress2rs; dch -f; map -a",
    "b3": f"strash; {M}; {M}; {M}; {M}; dc2; dch -f; map -a",
    "b4": f"strash; {M}; {M}; resyn2; dch; map",
    "b5": "strash; multi -m -F 30; sop; fx -z; strash; multi -m -F 30; sop; fx; strash; resyn2rs; dch -f; map -a",
    "c1": f"strash; {M}; &get -n; &deepsyn -T 300; &put; dch -f; map -a",
    "c2": "strash; &get -n; &deepsyn -T 300; &put; dch -f; map -a",
}
