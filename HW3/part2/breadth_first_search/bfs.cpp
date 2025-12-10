#include "bfs.h"

#include <cstdlib>
#include <omp.h>

#include "../common/graph.h"

#ifdef VERBOSE
#include "../common/CycleTimer.h"
#include <stdio.h>
#endif // VERBOSE

constexpr int ROOT_NODE_ID = 0;
constexpr int NOT_VISITED_MARKER = -1;

void vertex_set_clear(VertexSet *list)
{
    list->count = 0;
}

void vertex_set_init(VertexSet *list, int count)
{
    list->max_vertices = count;
    list->vertices = new int[list->max_vertices];
    vertex_set_clear(list);
}

void vertex_set_destroy(VertexSet *list)
{
    delete[] list->vertices;
}

// Take one step of "top-down" BFS.  For each vertex on the frontier,
// follow all outgoing edges, and add all neighboring vertices to the
// new_frontier.
void top_down_step(Graph g, VertexSet *frontier, VertexSet *new_frontier, int *distances)
{
#pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < frontier->count; i++)
    {
        int node = frontier->vertices[i];

        int start_edge = g->outgoing_starts[node];
        int end_edge = (node == g->num_nodes - 1) ? g->num_edges : g->outgoing_starts[node + 1];

        // attempt to add all neighbors to the new frontier
        for (int neighbor = start_edge; neighbor < end_edge; neighbor++)
        {
            int outgoing = g->outgoing_edges[neighbor];

            if (distances[outgoing] == NOT_VISITED_MARKER)
            {
                if (__sync_bool_compare_and_swap(&distances[outgoing], NOT_VISITED_MARKER,
                                                 distances[node] + 1))
                {
                    int index = __sync_fetch_and_add(&new_frontier->count, 1);
                    new_frontier->vertices[index] = outgoing;
                }
            }
        }
    }
}

long long bottom_up_step(
    Graph g, bool *frontier_bitmap, bool *new_frontier_bitmap, int *distances, int current_distance)
{
    long long new_frontier_count = 0;

#pragma omp parallel for reduction(+ : new_frontier_count) schedule(dynamic, 1024)
    for (int v = 0; v < g->num_nodes; v++)
    {
        if (distances[v] == NOT_VISITED_MARKER)
        {
            const Vertex *start = incoming_begin(g, v);
            const Vertex *end = incoming_end(g, v);

            for (const Vertex *u_ptr = start; u_ptr != end; u_ptr++)
            {
                int u = *u_ptr;

                if (frontier_bitmap[u])
                {
                    distances[v] = current_distance + 1;

                    new_frontier_bitmap[v] = true;
                    new_frontier_count++;

                    break;
                }
            }
        }
    }
    return new_frontier_count;
}

// Implements top-down BFS.
//
// Result of execution is that, for each node in the graph, the
// distance to the root is stored in sol.distances.
void bfs_top_down(Graph graph, solution *sol)
{

    VertexSet list1;
    VertexSet list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    VertexSet *frontier = &list1;
    VertexSet *new_frontier = &list2;

// initialize all nodes to NOT_VISITED
#pragma omp parallel for
    for (int i = 0; i < graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0)
    {

#ifdef VERBOSE
        double start_time = CycleTimer::current_seconds();
#endif

        vertex_set_clear(new_frontier);

        top_down_step(graph, frontier, new_frontier, sol->distances);

#ifdef VERBOSE
        double end_time = CycleTimer::current_seconds();
        printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
#endif

        // swap pointers
        VertexSet *tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;
    }

    // free memory
    vertex_set_destroy(&list1);
    vertex_set_destroy(&list2);
}

void bfs_bottom_up(Graph graph, solution *sol)
{
    bool *frontier_bitmap_1 = new bool[graph->num_nodes];
    bool *frontier_bitmap_2 = new bool[graph->num_nodes];

    bool *frontier = frontier_bitmap_1;
    bool *new_frontier = frontier_bitmap_2;

    long long frontier_count = 1;
    int current_distance = 0;

// initialize all nodes to NOT_VISITED
#pragma omp parallel for
    for (int i = 0; i < graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

#pragma omp parallel for
    for (int i = 0; i < graph->num_nodes; i++)
    {
        frontier[i] = false;
        new_frontier[i] = false;
    }

    // setup frontier with the root node
    frontier[ROOT_NODE_ID] = true; // [!] 點陣圖的 root
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier_count != 0)
    {
#ifdef VERBOSE
        double start_time = CycleTimer::current_seconds();
#endif

        frontier_count
            = bottom_up_step(graph, frontier, new_frontier, sol->distances, current_distance);

#ifdef VERBOSE
        double end_time = CycleTimer::current_seconds();
        printf("frontier=%-10lld %.4f sec\n", frontier_count, end_time - start_time);
#endif

        bool *tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;

#pragma omp parallel for
        for (int i = 0; i < graph->num_nodes; i++)
        {
            new_frontier[i] = false;
        }

        current_distance++;
    }

    // free memory
    delete[] frontier_bitmap_1;
    delete[] frontier_bitmap_2;
}

void convert_vertexset_to_bitmap(VertexSet *vset, bool *bitmap)
{
#pragma omp parallel for
    for (int i = 0; i < vset->count; i++)
    {
        bitmap[vset->vertices[i]] = true;
    }
}

void convert_bitmap_to_vertexset(bool *bitmap, int num_nodes, VertexSet *vset)
{
    vset->count = 0;
#pragma omp parallel for
    for (int i = 0; i < num_nodes; i++)
    {
        if (bitmap[i])
        {
            int index = __sync_fetch_and_add(&vset->count, 1);
            vset->vertices[index] = i;
        }
    }
}

void bfs_hybrid(Graph graph, solution *sol)
{
    VertexSet list1;
    VertexSet list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    bool *bitmap1 = new bool[graph->num_nodes];
    bool *bitmap2 = new bool[graph->num_nodes];

#pragma omp parallel for
    for (int i = 0; i < graph->num_nodes; i++)
    {
        bitmap1[i] = false;
        bitmap2[i] = false;
    }

    VertexSet *frontier_vset = &list1;
    VertexSet *new_frontier_vset = &list2;

    bool *frontier_bitmap = bitmap1;
    bool *new_frontier_bitmap = bitmap2;

    int current_distance = 0;

    frontier_vset->vertices[frontier_vset->count++] = ROOT_NODE_ID;
    frontier_bitmap[ROOT_NODE_ID] = true;
    sol->distances[ROOT_NODE_ID] = 0;

    long long frontier_count = 1;

    const int TBU_THRESHOLD = graph->num_nodes / 20;
    const int BTU_THRESHOLD = graph->num_nodes / 50;

    bool is_top_down = true;

    while (frontier_count != 0)
    {
        if (is_top_down)
        {
            vertex_set_clear(new_frontier_vset);
            top_down_step(graph, frontier_vset, new_frontier_vset, sol->distances);
            frontier_count = new_frontier_vset->count;

            VertexSet *tmp_vset = frontier_vset;
            frontier_vset = new_frontier_vset;
            new_frontier_vset = tmp_vset;

            if (frontier_count > TBU_THRESHOLD)
            {
                is_top_down = false;
                convert_vertexset_to_bitmap(frontier_vset, frontier_bitmap);
            }
        }
        else
        {
            frontier_count = bottom_up_step(graph, frontier_bitmap, new_frontier_bitmap,
                                            sol->distances, current_distance);

            bool *tmp_bitmap = frontier_bitmap;
            frontier_bitmap = new_frontier_bitmap;
            new_frontier_bitmap = tmp_bitmap;

#pragma omp parallel for
            for (int i = 0; i < graph->num_nodes; i++)
                new_frontier_bitmap[i] = false;

            if (frontier_count < BTU_THRESHOLD)
            {
                is_top_down = true;
                convert_bitmap_to_vertexset(frontier_bitmap, graph->num_nodes, frontier_vset);
            }
        }
        current_distance++;
    }

    // free memory
    vertex_set_destroy(&list1);
    vertex_set_destroy(&list2);
    delete[] bitmap1;
    delete[] bitmap2;
}