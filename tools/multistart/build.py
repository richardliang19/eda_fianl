"""Side-by-side build of cada0005 with optional opening and trial exchanges."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
import sys

adaptive = "--adaptive" in sys.argv
study = "--patience-study" in sys.argv or adaptive
here = Path(__file__).resolve().parent
root = here.parents[1]
sa = root / "third_party/cada0005/SA"
out = root / "runs/multistart/build"
if study:
    out = out.with_name("build_adaptive" if adaptive else "build_patience")
out.mkdir(parents=True, exist_ok=True)


def change(s, a, b, n=1):
    assert s.count(a) == n, (a, s.count(a))
    return s.replace(a, b)


main = (sa / "src/main/main.cpp").read_text()
main = change(
    main,
    "    const int library_sa_rounds",
    """    if(argc==3 && string(argv[1])=="--deep"){
        Abc_Start();
        return Cmd_CommandExecute(Abc_FrameGetGlobalFrame(),argv[2]);
    }
    const int library_sa_rounds""",
)
main = change(
    main,
    "    auto start = std::chrono::steady_clock::now();",
    """    auto start = std::chrono::steady_clock::now();
    if(const char *epoch=getenv("MS_EPOCH"))
        start=std::chrono::steady_clock::time_point(std::chrono::nanoseconds(stoll(epoch)));""",
)
main = change(
    main, "    script_exe(write_verilog,", "    if(!initial_blif) script_exe(write_verilog,"
)
main = change(
    main, "    //////// first use deepsyn", "    if(!initial_blif){\n    //////// first use deepsyn"
)
main = change(main, "    /////// choose a best map", "    }\n    /////// choose a best map")
# Keep the original search steps on the root. A challenger is already synthesized.
cost = (sa / "src/cost/cost.cpp").read_text()
cost = change(
    cost,
    "    std::remove(_output_file.c_str());",
    "    // Keep the last complete output visible during a checkpoint.",
)
sources = {"main.cpp": main, "cost.cpp": cost}
for name in ["init_cmd_sa", "cmd_sa_new", "lib_sa"]:
    s = (sa / ("src/SA/" + name + ".cpp")).read_text()
    s = s.replace("extern CostMgr* costMgr;", '#include "exchange.h"\nextern CostMgr* costMgr;')
    if name == "init_cmd_sa":
        s = change(
            s,
            "        string act = get_command(action);",
            """        string act = get_command(action);
        bool migrated=migration::import_cmd(act);""",
            2,
        )
        s = change(
            s,
            "                best_action = cur_action;",
            "                best_action = cur_action; migration::publish_cmd(cur_action,orig_cost);",
            2,
        )
    if name == "cmd_sa_new":
        tail = s[s.index("vector<string> new_cmd_simulated_annealing_using_turtle(") :]
        mid = s[s.index("vector<string> ", s.index("return best_action;")) : len(s) - len(tail)]
        s = s.replace(mid, "/*unused mapping*/")
        s = change(
            s,
            """        for (int j = 0; j < round; j++) {
            revise_cur_actions(cur_action);
        }""",
            """        string imported;
        bool migrated=migration::import_cmd(imported);
        if(migrated)cur_action.push_back(imported);
        else for(int j=0;j<round;++j)revise_cur_actions(cur_action);""",
            2,
        )
        s = change(
            s,
            "                best_action = cur_action;",
            "                best_action = cur_action; migration::publish_cmd(cur_action,orig_cost);",
            2,
        )
    if name == "lib_sa":
        s = change(
            s,
            "        bool temp;\n        // if (buf_flag)",
            "        bool temp=false;\n        bool migrated=migration::import_lib(temp_dic,timing_dic);\n        // if (buf_flag)",
        )
        s = change(
            s,
            "        // bool temp = false;\n        // write_genlib",
            "        bool migrated=migration::import_lib(temp_dic,timing_dic);\n        // bool temp = false;\n        // write_genlib",
        )
        s = change(
            s,
            "                gate_cost_dic = temp_dic;",
            "                migration::publish_lib(temp_dic,timing_dic,orig_cost);\n                gate_cost_dic = temp_dic;",
            2,
        )
    kind = "lib" if name == "lib_sa" else "cmd"
    s = change(
        s,
        "        double diff = cost_diff(orig_cost, after_cost, init_cost);",
        f'''        if(migrated)migration::report("{kind}",orig_cost,after_cost,best_cost);
        double diff = cost_diff(orig_cost, after_cost, init_cost);''',
        2,
    )
    if name == "cmd_sa_new":
        s = s.replace("/*unused mapping*/", mid)
    sources[name + ".cpp"] = s
deep = (sa / "engine/abc/src/aig/gia/giaDeep.c").read_text()
idx = deep.index("\nGia_Man_t * Gia_ManDeepSynOne(")
part = deep[idx:]
part = change(
    part,
    "    Abc_Random(1);",
    """    const char* budget=getenv("MS_DEEP_CAP");
    double cap=budget?atof(budget):0, last=0, saved=-1;
    Abc_Random(1);""",
)
part = change(
    part,
    "        if ( TimeOut && fChange )",
    """        if(cap>0){
            double t=(double)(Abc_Clock()-clkStart)/CLOCKS_PER_SEC;
            if(fChange)last=t;
            if(saved<0 || (fChange && t-saved>cap/8)){
                Gia_AigerWrite(pNew,"interim.aig",0,0,0);
                rename("interim.aig","last.aig");
                saved=t;
            }
            if(t>=cap || (t>=70 && t-last>120))break;
        }
        if ( TimeOut && fChange )""",
)
if study:
    part = change(
        part,
        "    double cap=budget?",
        '    int native=getenv("MS_NATIVE_STOP")!=NULL;\n    double cap=budget?',
    )
    part = change(
        part,
        "            if(t>=cap || (t>=70 && t-last>120))break;",
        r"""
            if(fChange || t>=cap || (!native && t-last>120)){
                fprintf(stderr,"deep cpu=%.3f iter=%d ands=%d idle=%.3f stop=%s\n",
                    t,i,Gia_ManAndNum(pNew),t-last,
                    t>=cap?"cap":(!native && t-last>120)?"patience":"progress");
            }
            if(t>=cap || (!native && t-last>120))break;""",
    )
if adaptive:
    part = change(
        part,
        "    int native=getenv",
        """    int adaptive=getenv("MS_ADAPTIVE")!=NULL;
    double first=-1;
    int native=getenv""",
    )
    part = change(
        part,
        "            if(fChange)last=t;",
        """            if(first<0)first=t;
            if(fChange)last=t;
            // Extend patience only for searches which kept finding smaller AIGs.
            double patience=120.;
            if(adaptive) patience=fmin(cap/4., fmax(fmin(120.,cap/4.), (last-first)/3.));""",
    )
    assert part.count("!native && t-last>120") == 3
    part = part.replace("!native && t-last>120", "!native && t-last>patience")
    part = change(part, "idle=%.3f stop=", "idle=%.3f patience=%.3f stop=")
    part = change(part, "Gia_ManAndNum(pNew),t-last,", "Gia_ManAndNum(pNew),t-last,patience,")
sources["giaDeep.c"] = deep[:idx] + part
sources["search_experiments.cpp"] = (sa / "src/main/search_experiments.cpp").read_text()


def compile_source(item):
    name, data = item
    source = out / name
    obj = source.with_suffix(".o")
    if not source.exists() or source.read_text() != data:
        source.write_text(data)
    if not obj.exists() or obj.stat().st_mtime < max(
        source.stat().st_mtime, (here / "exchange.h").stat().st_mtime
    ):
        flags = "gcc -std=gnu11" if name.endswith(".c") else "g++ -std=c++17"
        sp.run(
            flags.split()
            + " -O3 -DNDEBUG -w -DABC_USE_STDINT_H -D__STDC_LIMIT_MACROS -D__STDC_FORMAT_MACROS -fno-pie -Isrc/cost -Isrc/SA -Isrc/main -Iinclude -Iengine/abc/src -Iengine/abc/src/aig/gia".split()
            + ["-I", here, "-c", source, "-o", obj],
            cwd=sa,
            check=True,
        )
    return obj


with ThreadPoolExecutor(6) as pool:
    objs = list(pool.map(compile_source, sources.items()))
sp.run(
    ["g++", "-no-pie", "-o", out / "solver.new", *objs]
    + "-Llib -Wl,--start-group -lcost -lSA -lparser -labc -ldesign_compiler -lgreedy -lgradient -lutil -lmio_library -labcc -Wl,--end-group -lm -lz -ldl -lpthread".split(),
    cwd=sa,
    check=True,
)
(out / "solver.new").replace(out / "solver")
