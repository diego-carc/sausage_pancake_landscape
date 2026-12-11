#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>


#include "./simulators.cuh"

void print_usage(const char* executable){
    std::cout
        << "Usage:\n"
        << "  " << executable << " [options]\n\n"
        << "Required options:\n"
        << "  --n_cells INTEGER\n"
        << "  --prots_per_cell INTEGER\n"
        << "  --n_time_steps INTEGER\n"
        << "  --steps_to_redraw INTEGER\n"
        << "  --r_max FLOAT\n"
        << "  --r_min FLOAT\n"
        << "  --l_max FLOAT\n"
        << "  --pi_rep FLOAT\n"
        << "  --pi_adh FLOAT\n"
        << "  --cos_alpha FLOAT\n"
        << "  --dt FLOAT\n\n"
        << "Other options:\n"
        << "  --any BOOL (true/false or 1/0; default: false)\n"
        << "  --help\n";
}

int parse_int(
    const std::string& text,
    const std::string& option)
{
    try{
        std::size_t parsed = 0;
        int value = std::stoi(text, &parsed);

        if (parsed != text.size()){
            throw std::invalid_argument("Trailing characters.");
        }

        return value;
    }
    catch (const std::exception&){
        throw std::invalid_argument(
            "Invalid integer for " + option + ": " + text);
    }
}

float parse_float(
    const std::string& text,
    const std::string& option)
{
    try{
        std::size_t parsed = 0;
        float value = std::stof(text, &parsed);

        if (parsed != text.size() || !std::isfinite(value)){
            throw std::invalid_argument("Invalid floating-point value.");
        }

        return value;
    }
    catch (const std::exception&){
        throw std::invalid_argument(
            "Invalid number for " + option + ": " + text);
    }
}

bool parse_bool(const std::string& text, const std::string& option){
    if (text == "true" || text == "1") return true;
    if (text == "false" || text == "0") return false;

    throw std::invalid_argument(
        "Invalid boolean for " + option + ": " + text +
        " (expected true, false, 1, or 0)");
}

int main(int argc, char* argv[]){

    // Default arguments
    bool any = false;

    try{
        if (argc == 1){
            print_usage(argv[0]);
            return 1;
        }

        // Each option starts with an empty value.
        std::map<std::string, std::string> arguments{
            {"--n_cells", ""},
            {"--prots_per_cell", ""},
            {"--n_time_steps", ""},
            {"--steps_to_redraw", ""},
            {"--r_max", ""},
            {"--r_min", ""},
            {"--l_max", ""},
            {"--pi_rep", ""},
            {"--pi_adh", ""},
            {"--cos_alpha", ""},
            {"--dt", ""},
            {"--any",""}
        };

        for (int i = 1; i < argc; i++){
            std::string option = argv[i];

            if (option == "--help"){
                print_usage(argv[0]);
                return 0;
            }

            auto argument = arguments.find(option);

            if (argument == arguments.end()){
                throw std::invalid_argument(
                    "Unknown option: " + option);
            }

            if (!argument->second.empty()){
                throw std::invalid_argument(
                    "Repeated option: " + option);
            }

            if (i + 1 >= argc){
                throw std::invalid_argument(
                    "Missing value for " + option);
            }

            std::string value = argv[++i];

            if (value.empty() || value.compare(0, 2, "--") == 0){
                throw std::invalid_argument(
                    "Missing value for " + option);
            }

            argument->second = value;
        }

        // Check that every required argument was supplied.
        for (const auto& argument : arguments){
            if (argument.first != "--any" && argument.second.empty()){
                throw std::invalid_argument(
                    "Missing required option: " + argument.first);
            }
        }

        int n_cells = parse_int(
            arguments.at("--n_cells"), "--n_cells");

        int prots_per_cell = parse_int(
            arguments.at("--prots_per_cell"), "--prots_per_cell");

        int n_time_steps = parse_int(
            arguments.at("--n_time_steps"), "--n_time_steps");

        int steps_to_redraw = parse_int(
            arguments.at("--steps_to_redraw"), "--steps_to_redraw");

        float r_max = parse_float(
            arguments.at("--r_max"), "--r_max");

        float r_min = parse_float(
            arguments.at("--r_min"), "--r_min");
            
        float l_max = parse_float(
            arguments.at("--l_max"), "--l_max");

        float pi_rep = parse_float(
            arguments.at("--pi_rep"), "--pi_rep");

        float pi_adh = parse_float(
            arguments.at("--pi_adh"), "--pi_adh");

        float cos_alpha = parse_float(
            arguments.at("--cos_alpha"), "--cos_alpha");

        float dt = parse_float(
            arguments.at("--dt"), "--dt");

        if (!arguments.at("--any").empty()){
            any = parse_bool(arguments.at("--any"), "--any");
        }

        BasicSimulation simulation{
            n_cells,
            prots_per_cell,
            n_time_steps,
            steps_to_redraw,
            r_max,
            r_min,
            l_max,
            pi_rep,
            pi_adh,
            cos_alpha,
            dt,
            any
        };

        simulation.init_cells();
        simulation.init_protrusions();
        simulation.integrate();

        return 0;
    }
    catch (const std::exception& error){
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}