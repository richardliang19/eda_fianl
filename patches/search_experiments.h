#ifndef SEARCH_EXPERIMENTS_H
#define SEARCH_EXPERIMENTS_H

#include <map>
#include <string>
#include <vector>

bool restart_with_prefix(bool generated, bool turtle, bool buffered,
                         const std::string& original, std::string& active,
                         std::vector<std::string>& tail, std::vector<std::string>& actions,
                         double& low, double& high, double& global,
                         std::map<std::string, std::pair<std::string, double>>& weights);

void library_tpe(bool turtle, bool buffered, double& low, double& global,
                 std::map<std::string, std::pair<std::string, double>>& weights,
                 std::map<std::string, std::vector<double>>& timing);

#endif
