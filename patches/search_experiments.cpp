#include "search_experiments.h"

#include "cmd_sa_new.h"
#include "cost.h"
#include "libMgr.h"
#include "parser.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <set>

extern my_RandomNumGen Rand;
extern CostMgr* costMgr;
extern AbcMgr* abcMgr;

namespace {

using Weights = map<string, pair<string, double>>;
using Timing = map<string, vector<double>>;

bool usable(double cost) {
    return std::isfinite(cost) && cost > 0 && cost < FLT_MAX;
}

void checkpoint(bool turtle, bool buffered, double score,
                double& low, double& global, Weights& weights) {
    const string write_library = buffered ? "write_lib " : "write_genlib ";
    const string extension = buffered ? "_liberty.lib" : ".genlib";
    if (score < low) {
        low = score;
        if (turtle) {
            costMgr->change_turtle_low_effort_name();
            costMgr->set_turtle_low_best_dic(weights);
            abccmd(write_library + "turtle_low_best" + extension);
        } else {
            costMgr->change_low_effort_name();
            costMgr->set_low_best_dic(weights);
            abccmd(write_library + "low_best" + extension);
        }
    }
    if (score < global) {
        global = score;
        costMgr->change_name();
        costMgr->set_best_dic(weights);
        abccmd(write_library + "best" + extension);
    }
}

double score_structure(bool turtle, bool temporary_library = false) {
    return turtle ? costMgr->cost_cal_use_turtle(0, temporary_library, true)
                  : costMgr->cost_cal(0, true);
}

void revise_library(bool buffered, Weights& weights, Timing& timing) {
    if (buffered)
        sclMgr->revise_scllib(timing, weights);
    else
        mioMgr->revise_genlib(timing, weights);
}

vector<string> generated_prefix() {
    // Sample families with equal probability and then use the champion's flags.
    static const vector<vector<ACTION2>> families = {
        {ACTION2::REWRITE, ACTION2::REFACTOR, ACTION2::DC2, ACTION2::ABC9DC2},
        {ACTION2::RESUB, ACTION2::SHARE, ACTION2::ORCHESTRATE},
        {ACTION2::BALANCE, ACTION2::ABC9BALANCE, ACTION2::ABC9BLUT,
         ACTION2::ABC9DSDB, ACTION2::ABC9SOPB},
        {ACTION2::ABC9DEEPSYN, ACTION2::ABC9JF}
    };
    const unsigned blocks = 2 + Rand() % 5;
    vector<string> script;
    for (unsigned i = 0; i < blocks; ++i) {
        const auto& operators = families[Rand() % families.size()];
        script.push_back(get_command(operators[Rand() % operators.size()]) + "; strash");
    }
    return script;
}

uint64_t mix(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// Fingerprint the AIG topology including complement bits and ordered ports.
uint64_t aig_fingerprint() {
    auto* network = Abc_FrameReadNtk(abcMgr->get_Abc_Frame_t());
    vector<uint64_t> hashes(Abc_NtkObjNumMax(network));
    hashes[Abc_ObjId(Abc_AigConst1(network))] = mix(1) << 1;
    Abc_Obj_t* object;
    int i;
    Abc_NtkForEachPi(network, object, i)
        hashes[Abc_ObjId(object)] = mix(2 + i) << 1;
    Abc_NtkForEachNode(network, object, i) {
        uint64_t a = hashes[Abc_ObjFaninId0(object)] ^ Abc_ObjFaninC0(object);
        uint64_t b = hashes[Abc_ObjFaninId1(object)] ^ Abc_ObjFaninC1(object);
        if (a > b)
            std::swap(a, b);
        hashes[Abc_ObjId(object)] = mix(mix(a + 1) ^ b) << 1;
    }
    uint64_t signature = 0;
    Abc_NtkForEachPo(network, object, i)
        signature = mix(signature ^ hashes[Abc_ObjFaninId0(object)] ^ Abc_ObjFaninC0(object));
    return signature;
}

bool apply_actions(const vector<string>& actions) {
    for (const auto& action : actions)
        if (abccmd(action))
            return false;
    return true;
}

constexpr std::array<const char*, 8> gate_types = {
    "and", "nand", "or", "nor", "xor", "xnor", "buf", "not"
};
using Point = std::array<double, gate_types.size() * 2>;

struct Trial {
    double cost;
    Point point;
};

struct Kernel {
    double center;
    double width;
    double normalization;
};

class ParzenDensity {
public:
    explicit ParzenDensity(vector<double> values) {
        std::sort(values.begin(), values.end());
        const double min_width = 1.0 / (values.size() + 2);
        for (size_t i = 0; i < values.size(); ++i) {
            double left = i ? values[i - 1] : 0;
            double right = i + 1 < values.size() ? values[i + 1] : 1;
            double width = std::max({values[i] - left, right - values[i], min_width});
            kernels.push_back(make_kernel(values[i], width));
        }
        kernels.push_back(make_kernel(0.5, 1.0)); // prior
    }

    double draw(std::mt19937& random) const {
        const auto& k = kernels[std::uniform_int_distribution<size_t>(0, kernels.size() - 1)(random)];
        std::normal_distribution<double> normal(k.center, k.width);
        double x;
        do {
            x = normal(random);
        } while (x < 0 || x > 1);
        return x;
    }

    double density(double x) const {
        double total = 0;
        for (const auto& k : kernels) {
            double z = (x - k.center) / k.width;
            total += std::exp(-0.5 * z * z) * k.normalization;
        }
        return total / kernels.size();
    }

private:
    static Kernel make_kernel(double center, double width) {
        constexpr double sqrt_two = 1.4142135623730951;
        const double mass = std::erf((1 - center) / (width * sqrt_two))
                            - std::erf(-center / (width * sqrt_two));
        return {center, width, 1.0 / (width * mass)};
    }

    vector<Kernel> kernels;
};

Point propose(const vector<Trial>& trials, std::mt19937& random) {
    Point point;
    if (trials.size() < 8) {
        std::uniform_real_distribution<double> uniform(0, 1);
        for (auto& x : point)
            x = uniform(random);
        return point;
    }

    vector<Trial> sorted = trials;
    std::stable_sort(sorted.begin(), sorted.end(), [](const Trial& a, const Trial& b) {
        return a.cost < b.cost;
    });
    const size_t good_count = (sorted.size() + 3) / 4;
    // The objective is local to this structure. Fit independent, bounded
    // Parzen estimators for the lower-cost quartile and the other trials.
    for (size_t i = 0; i < point.size(); ++i) {
        vector<double> good, bad;
        for (size_t j = 0; j < sorted.size(); ++j)
            (j < good_count ? good : bad).push_back(sorted[j].point[i]);
        const ParzenDensity lower(good);
        const ParzenDensity higher(bad);
        double best_ratio = -1;
        for (int draw = 0; draw < 24; ++draw) {
            double x = lower.draw(random);
            double ratio = lower.density(x) / higher.density(x);
            if (ratio > best_ratio) {
                best_ratio = ratio;
                point[i] = x;
            }
        }
    }
    return point;
}

int library_sa_evaluations() {
    // Match one full library-SA pass's cooling schedule including its baseline.
    int count = 1;
    float cooling = 0.85;
    for (float temperature = 500; temperature > 0.5; ++count) {
        temperature *= cooling;
        if (temperature > 200 && cooling <= 0.95)
            cooling += 0.01;
        else if (cooling >= 0.85)
            cooling -= 0.01;
    }
    return count;
}

bool write_turtle_candidate(Weights weights, Timing& timing) {
    // write_genlib adjusts area in-place. Keep the search coordinates intact.
    bool penalty = false;
    write_genlib("./temp.genlib", weights, timing, 0, penalty);
    return abccmd("super -I 4 -L 2 ./temp.genlib") == 0;
}

} // namespace

bool restart_with_prefix(bool generated, bool turtle, bool buffered, const string& original,
                         string& active, vector<string>& tail, vector<string>& actions,
                         double& low, double& high, double& global, Weights& weights) {
    const string sharing = "multi -m -F 16; sop; fx -z; strash; resyn2; ";
    const std::array<string, 3> fixed = {
        "compress2rs; compress2rs; map -a",
        sharing + "map -a",
        sharing + sharing + "resyn2; dch; map"
    };
    const string selected = "eda_restart.blif";
    const string candidate = "eda_candidate.blif";
    vector<string> best_tail;
    double best = FLT_MAX;
    std::set<uint64_t> seen;
    string best_prefix;
    int tested = 0;
    if (!abccmd(active) && !abccmd("strash"))
        seen.insert(aig_fingerprint());

    for (size_t i = 0; i < fixed.size(); ++i) {
        const vector<string> prefix = generated ? generated_prefix() : vector<string>{fixed[i]};
        if (abccmd(original) || abccmd("strash") || !apply_actions(prefix) ||
            abccmd("strash") || !seen.insert(aig_fingerprint()).second ||
            abccmd("write_blif " + candidate))
            continue;

        string script;
        for (const auto& command : prefix)
            script += command + "; ";
        vector<string> local_best_tail;
        double local_best = score_structure(turtle);
        for (int trial = 0; trial < 4; ++trial) {
            vector<string> proposal = local_best_tail;
            proposal.push_back(get_command(get_action2()));
            if (abccmd("read_blif " + candidate) || abccmd("strash") || !apply_actions(proposal))
                continue;
            double score = score_structure(turtle);
            if (usable(score) && (!usable(local_best) || score < local_best)) {
                local_best = score;
                local_best_tail = std::move(proposal);
            }
        }
        ++tested;
        if (usable(local_best) && local_best < best) {
            std::filesystem::copy_file(candidate, selected + ".next",
                                       std::filesystem::copy_options::overwrite_existing);
            best = local_best;
            best_tail = std::move(local_best_tail);
            best_prefix = script;
        }
        std::fprintf(stderr, "EDA_PREFIX %d %zu %.9g %s\n", turtle, i, local_best, script.c_str());
    }
    if (!usable(best) || abccmd("read_blif " + selected + ".next") ||
        abccmd("strash") || !apply_actions(best_tail))
        return false;
    double reproduced = score_structure(turtle);
    if (!usable(reproduced))
        return false;
    std::filesystem::rename(selected + ".next", selected);
    active = "read_blif " + selected;
    tail = best_tail;
    actions = {"strash"};
    actions.insert(actions.end(), tail.begin(), tail.end());
    low = high = FLT_MAX;
    checkpoint(turtle, buffered, reproduced, low, global, weights);
    std::fprintf(stderr, "EDA_RESTART %d %d %.9g %.9g %zu %s\n", turtle, tested,
                 best, reproduced, tail.size(), best_prefix.c_str());
    return true;
}

void library_tpe(bool turtle, bool buffered, double& low, double& global,
                 Weights& weights, Timing& timing) {
    static std::mt19937 random([] {
        const char* seed = std::getenv("EDA_SA_SEED");
        return seed ? std::strtoul(seed, nullptr, 10) : 128752UL;
    }());
    const Weights base_weights = weights;
    const Timing base_timing = timing;
    vector<Trial> trials;
    Point center;
    center.fill(0.5);
    const double baseline = score_structure(turtle);
    const double old_low = low;
    if (usable(baseline)) {
        trials.push_back({baseline, center});
        checkpoint(turtle, buffered, baseline, low, global, weights);
    }

    const int evaluations = library_sa_evaluations();
    for (int i = 1; i < evaluations; ++i) {
        Point point = propose(trials, random);
        auto candidate = base_weights;
        auto candidate_timing = base_timing;
        for (size_t j = 0; j < gate_types.size(); ++j) {
            const char* gate = gate_types[j];
            // Area spans four of the champion's 10% steps in both directions.
            candidate.at(gate).second *= std::pow(1.1, 8 * (point[j] - 0.5));
            auto& delay = candidate_timing.at(gate)[0];
            delay = std::max(0.01, delay + point[j + gate_types.size()] - 0.5);
        }
        if (turtle) {
            if (!write_turtle_candidate(candidate, candidate_timing))
                continue;
        } else {
            revise_library(buffered, candidate, candidate_timing);
        }
        const double score = score_structure(turtle, true);
        if (!usable(score))
            continue;
        trials.push_back({score, point});
        if (score < low) {
            if (turtle) {
                std::filesystem::copy_file("./temp.genlib", "./contest.genlib",
                                           std::filesystem::copy_options::overwrite_existing);
                std::filesystem::copy_file("./temp.super", "./contest.super",
                                           std::filesystem::copy_options::overwrite_existing);
            }
            weights = std::move(candidate);
            timing = std::move(candidate_timing);
            if (turtle)
                revise_library(buffered, weights, timing);
            checkpoint(turtle, buffered, score, low, global, weights);
        }
    }

    if (!turtle)
        revise_library(buffered, weights, timing);
    std::fprintf(stderr, "EDA_TPE %d %zu %d %.9g %.9g %.9g\n",
                 turtle, trials.size(), evaluations, baseline, old_low, low);
}
