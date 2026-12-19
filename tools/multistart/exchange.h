// Only files produced by the native solver in this trial's private directory.
#include <fstream>
#include <iomanip>
#include <cstdio>
#include <cmath>
#include <cstdlib>
namespace migration {
using namespace std;
inline bool enabled(){return getenv("MS_MIGRATE")!=nullptr;}
inline void publish_cmd(const vector<string>& seq,double score){
    if(!enabled()||seq.empty()||seq.back().empty()||seq.back().size()>240)return;
    static double best=1e100;
    if(score>=best||!(score>0))return;
    best=score;
    ofstream("cmd.tmp")<<seq.back()<<"\n";
    rename("cmd.tmp","cmd.out");
}
inline bool import_cmd(string& act){
    if(!enabled())return false;
    ifstream file("cmd.in");
    string line;
    if(!getline(file,line))return false;
    remove("cmd.in");
    if(line.empty()||line.size()>240)return false;
    act=line;
    return true;
}
template<class W, class T> void publish_lib(const W& weights,const T& timing,double score){
    if(!enabled())return;
    static double best=1e100;
    if(score>=best||!(score>0))return;
    best=score;
    ofstream out("lib.tmp");
    for(auto &kv:weights){
        auto it=timing.find(kv.first);
        if(it==timing.end()||it->second.empty())continue;
        out<<setprecision(17)<<kv.first<<" "<<kv.second.second<<" "<<it->second[0]<<"\n";
    }
    out.close();
    rename("lib.tmp","lib.out");
}
template<class W, class T> bool import_lib(W& weights,T& timing){
    if(!enabled())return false;
    ifstream f("lib.in");
    if(!f)return false;
    string type;
    double area,delay;
    bool changed=false;
    while(f>>type>>area>>delay){
        if(!weights.count(type)||!timing.count(type)||timing[type].empty())continue;
        if(!isfinite(area)||!isfinite(delay)||area<=0||delay<=0)continue;
        changed|=weights[type].second!=area||timing[type][0]!=delay;
        weights[type].second=area;
        timing[type][0]=delay;
    }
    remove("lib.in");
    return changed;
}
inline void report(const char *kind,double old,double trial,double incumbent){
    ofstream("exchange.csv",ios::app)<<kind<<","<<setprecision(13)<<old<<","<<trial<<","<<incumbent<<"\n";
}
}
