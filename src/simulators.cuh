#pragma once

#include <memory>
#include <limits>
#include <stdexcept>

#include "./cells.cuh"
#include "./prot_forces.cuh"
#include "./mech_forces.cuh"
#include "./prot_dynamics.cuh"

#include "../external/yalla/include/inits.cuh"
#include "../external/yalla/include/solvers.cuh"
#include "../external/yalla/include/links.cuh"
#include "../external/yalla/include/vtk.cuh"

class Simulation{

    public:
        using Cell = cell<1>;
        using Cells = Solution<Cell, Grid_solver>;

        Simulation(
            int n_cells,
            int prots_per_cell,
            int n_time_steps,
            int steps_to_redraw,
            float r_max,
            float r_min,
            float l_max,
            float pi_rep,
            float pi_adh,
            float cos_alpha,
            float dt,
            bool any)
            : n_cells{n_cells},
              prots_per_cell{prots_per_cell},
              n_time_steps{n_time_steps},
              steps_to_redraw{steps_to_redraw},
              r_max{r_max},
              r_min{r_min},
              l_max{l_max},
              pi_rep{pi_rep},
              pi_adh{pi_adh},
              cos_alpha{cos_alpha},
              dt{dt},
              any{any}
        {
            if (n_cells <= 0 ||
                prots_per_cell < 0 ||
                n_time_steps < 0 ||
                steps_to_redraw <= 0 ||
                !(r_max > 0.f) ||
                !(r_min > 0.f) ||
                !(dt > 0.f)){

                throw std::invalid_argument(
                    "Invalid simulation parameters.");
            }
        }

        virtual ~Simulation() = default;

        void init_cells(){
            // Old links no longer belong to the new population.
            protrusions.reset();

            cells.reset(new Cells{n_cells});
            cells->cube_size = r_max;

            for (int i = 0; i < n_cells; i++){
                cells->h_X[i] = Cell{};
            }

            init_positions();
            init_angles();

            cells->copy_to_device();
        }

        void init_protrusions(){
            if (!cells){
                throw std::logic_error(
                    "Initialize cells before protrusions.");
            }

            protrusions.reset();

            // No Links object is required for a model without links.
            if (prots_per_cell == 0){
                return;
            }

            protrusions.reset(
                new Links{n_cells * prots_per_cell});

            init_links();

            // Contract: init_links fills host-side link endpoints.
            protrusions->copy_to_device();
        }

        void integrate(){

            // Validate object initiation
            if (!cells){
                throw std::logic_error(
                    "Initialize cells before integration.");
            }

            if (prots_per_cell > 0 && !protrusions){
                throw std::logic_error(
                    "Initialize protrusions before integration.");
            }

            mech_forces::set_parameters(pi_rep, pi_adh, r_max);
            prot_dynamics::set_parameters(l_max, cos_alpha, any);

            output.reset(new Vtk_output{"name"});
            for (int time_step = 0; time_step < n_time_steps; time_step++){

                if (protrusions && time_step % steps_to_redraw == 0) update_protrusions();

                advance_step();
            
                cells->copy_to_host();
                output->write_positions(*cells);
                if (protrusions) {
                    protrusions->copy_to_host();
                    output->write_links(*protrusions);
                }
            }      
        }

    protected:
        int n_cells;
        int prots_per_cell;
        int n_time_steps;
        int steps_to_redraw;

        float r_max;
        float r_min;
        float l_max;
        float pi_rep;
        float pi_adh;
        float cos_alpha;
        float dt;
        bool any;

        std::unique_ptr<Cells> cells;
        std::unique_ptr<Links> protrusions;
        std::unique_ptr<Vtk_output> output;

        virtual void init_positions() = 0;

        virtual void init_angles() = 0;

        virtual void init_links() = 0;

        virtual void update_protrusions() = 0;

        virtual void advance_step() = 0;
};

class BasicSimulation : public Simulation{

    public:
        using Simulation::Simulation;

    protected:
        void init_positions() override{
            float initial_separation = 0.8;
            random_sphere(r_min * initial_separation, *cells);
        }

        void init_angles() override{
            for (int i = 0; i < n_cells; i++){
                for (int p = 0; p < Cell::N_POLARITIES; p++){
                    cells->h_X[i].polarities[p].theta = 0.f;
                    cells->h_X[i].polarities[p].phi = 0.f;
                }
            }
        }

        void init_links() override{
            return;
        }

        void update_protrusions() override{
            prot_dynamics::greedy_redraw<Cell>(n_cells, prots_per_cell, cells->d_X, *protrusions);
        }

        void advance_step() override{
            auto prot_force = [this](const int n, const Cell* __restrict__ d_X, Cell* d_dX){
                if(protrusions){
                    return link_forces<Cell, prot_forces::constant_force<Cell>>(*protrusions, d_X, d_dX);}
            };
            
            cells->take_step<mech_forces::linear_force<Cell>>(dt, prot_force);
        }

};