#include "page_rank.h"

#include <cmath>
#include <cstdlib>
#include <omp.h>

#include "../common/graph.h"

// page_rank --
//
// g:           graph to process (see common/graph.h)
// solution:    array of per-vertex vertex scores (length of array is num_nodes(g))
// damping:     page-rank algorithm's damping parameter
// convergence: page-rank algorithm's convergence threshold
//
void page_rank(Graph g, double *solution, double damping, double convergence)
{

    // initialize vertex weights to uniform probability. Double
    // precision scores are used to avoid underflow for large graphs

    int nnodes = num_nodes(g);
    double equal_prob = 1.0 / nnodes;

#pragma omp parallel for
    for (int i = 0; i < nnodes; ++i)
    {
        solution[i] = equal_prob;
    }

    double *score_new = new double[nnodes];
    bool converged = false;
    double global_diff = 0.0;

    while (!converged)
    {
        global_diff = 0.0;
        double dangling_mass = 0.0;

#pragma omp parallel for reduction(+ : dangling_mass)
        for (int i = 0; i < nnodes; ++i)
        {
            if (outgoing_end(g, i) - outgoing_begin(g, i) == 0)
            {
                dangling_mass += solution[i];
            }
        }

        double dangling_contribution = (damping * dangling_mass) / nnodes;

#pragma omp parallel for
        for (int i = 0; i < nnodes; ++i)
        {
            double sum = 0.0;

            const Vertex *start = incoming_begin(g, i);
            const Vertex *end = incoming_end(g, i);

            for (const Vertex *v = start; v != end; ++v)
            {
                int vj = *v;
                sum += solution[vj] / (double)(outgoing_end(g, vj) - outgoing_begin(g, vj));
            }

            score_new[i] = (damping * sum) + (1.0 - damping) / nnodes;

            score_new[i] += dangling_contribution;
        }

#pragma omp parallel for reduction(+ : global_diff)
        for (int i = 0; i < nnodes; ++i)
        {
            global_diff += std::abs(score_new[i] - solution[i]);
        }
        converged = (global_diff < convergence);

#pragma omp parallel for
        for (int i = 0; i < nnodes; ++i)
        {
            solution[i] = score_new[i];
        }
    }

    delete[] score_new;
}