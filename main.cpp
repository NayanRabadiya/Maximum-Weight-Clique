#include <mpi.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>

using namespace std;

struct Node
{
    int id, p, c;
    double ratio;
};

int N, E, B;
double density;
vector<Node> vertices;
vector<vector<bool>> adjMatrix;
int global_max_profit = 0;
vector<int> global_best_clique;

#define TAG_REQUEST 1
#define TAG_TASK 2
#define STOP_SIGNAL -1

bool constructGraph(const string &filename)
{
    ifstream infile(filename);
    if (!infile)
    {
        cerr << "file opening error: " << filename << "\n";
        return false;
    }
    infile >> N >> E >> B;
    density = ((double)E * 2) / (N * (N - 1));
    vertices.resize(N);
    for (int i = 0; i < N; ++i)
    {
        vertices[i].id = i;
        infile >> vertices[i].p >> vertices[i].c;
        vertices[i].ratio = (double)vertices[i].p / vertices[i].c;
    }
    // sort vertices based on ration of profit by cost
    sort(vertices.begin(), vertices.end(), [](const Node &a, const Node &b)
         { return a.ratio > b.ratio; });

    // map node id to new index in Vertices
    vector<int> pos(N);
    for (int i = 0; i < N; ++i)
        pos[vertices[i].id] = i;

    adjMatrix.assign(N, vector<bool>(N, false));
    for (int i = 0; i < E; ++i)
    {
        int u, v;
        infile >> u >> v;
        adjMatrix[pos[u]][pos[v]] = true;
        adjMatrix[pos[v]][pos[u]] = true;
    }
    return true;
}

int colorBound(const vector<int> &cand)
{
    vector<int> sorted = cand;
    sort(sorted.begin(), sorted.end(), [](int a, int b)
         { return vertices[a].p > vertices[b].p; });

    vector<vector<int>> colors;
    int bound = 0;

    for (int v : sorted)
    {
        bool isColored = false;
        for (auto &cls : colors)
        {
            bool canBeColored = true;
            for (int u : cls)
            {
                if (adjMatrix[v][u])
                {
                    canBeColored = false;
                    break;
                }
            }
            if (canBeColored)
            {
                cls.push_back(v);
                isColored = true;
                break;
            }
        }
        if (!isColored)
        {
            colors.push_back({v});
            bound += vertices[v].p;
        }
    }
    return bound;
}

int fractKnpsackBound(const vector<int> &cand, int remaining_budget)
{
    vector<int> sorted = cand;
    // sort(sorted.begin(), sorted.end(), [](int a, int b)
    //      { return vertices[a].ratio > vertices[b].ratio; });

    // reverse(sorted.begin(), sorted.end());
    double bound = 0;
    int curr_cost = 0;
    for (int i = sorted.size() - 1; i >= 0; i--)
    {
        int v = sorted[i];
        if (curr_cost + vertices[v].c <= remaining_budget)
        {
            curr_cost += vertices[v].c;
            bound += vertices[v].p;
        }
        else
        {
            int remain = remaining_budget - curr_cost;
            bound += (vertices[v].ratio * remain);
            break;
        }
    }

    return (int)bound;
}

void findClique(vector<int> C_cand, int curr_profit, int curr_cost, vector<int> &curr_clique)
{
    if (C_cand.empty())
        return;

    int U_color = colorBound(C_cand);
    if (curr_profit + U_color <= global_max_profit)
        return;

    int U_knap = fractKnpsackBound(C_cand, B - curr_cost);
    if (curr_profit + U_knap <= global_max_profit)
        return;

    while (!C_cand.empty())
    {
        int v = C_cand.back();
        C_cand.pop_back();

        if (curr_cost + vertices[v].c <= B)
        {
            int new_profit = curr_profit + vertices[v].p;
            int new_cost = curr_cost + vertices[v].c;
            curr_clique.push_back(v);

            if (new_profit > global_max_profit)
            {
                global_max_profit = new_profit;
                global_best_clique = curr_clique;
            }

            vector<int> C_next;
            C_next.reserve(C_cand.size());
            for (int u : C_cand)
                if (adjMatrix[v][u])
                    C_next.push_back(u);

            findClique(C_next, new_profit, new_cost, curr_clique);
            curr_clique.pop_back();
        }
    }
}

static void writeOutput(const string &outfile, int profit, vector<int> &clique)
{
    sort(clique.begin(), clique.end(), [](int a, int b)
         { return vertices[a].id < vertices[b].id; });

    ofstream out(outfile);
    out << profit << "\n";
    for (int v : clique)
        out << vertices[v].id << " ";
}

void singleRank(const string &outfile, int rank, int size)
{
    if (rank != 0)
        return;

    for (int i = 0; i < N; ++i)
    {
        if (vertices[i].c > B)
            continue;

        if (vertices[i].p > global_max_profit)
        {
            global_max_profit = vertices[i].p;
            global_best_clique = {i};
        }

        vector<int> initial_cand;
        // in reverse order to keep initial_cand in ascending order of ratio so findClique picks from higher ratio first
        for (int j = N - 1; j > i; --j)
            if (adjMatrix[i][j])
                initial_cand.push_back(j);

        vector<int> curr_clique = {i};
        findClique(initial_cand, vertices[i].p, vertices[i].c, curr_clique);
    }
    writeOutput(outfile, global_max_profit, global_best_clique);
}

void roundRobin(const string &outfile, int rank, int size)
{
    int local_max_profit = 0;
    vector<int> local_best_clique;

    int shared_global_max = 0;
    MPI_Win win;
    MPI_Win_create(&shared_global_max, sizeof(int), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    // distribute index round robin
    for (int i = rank; i < N; i += size)
    {
        // get latest global bound before processing each vertex
        int updated_max = 0;
        MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
        MPI_Get(&updated_max, 1, MPI_INT, 0, 0, 1, MPI_INT, win);
        MPI_Win_unlock(0, win);

        global_max_profit = (updated_max > global_max_profit) ? updated_max : global_max_profit;

        if (vertices[i].c > B)
            continue;

        if (vertices[i].p > local_max_profit)
        {
            local_max_profit = vertices[i].p;
            local_best_clique = {i};
        }

        if (global_max_profit > local_max_profit)
            global_best_clique.clear();
        else
            global_best_clique = local_best_clique;

        vector<int> initial_cand;
        for (int j = N - 1; j > i; --j)
            if (adjMatrix[i][j])
                initial_cand.push_back(j);

        int before = global_max_profit;
        vector<int> curr_clique = {i};
        findClique(initial_cand, vertices[i].p, vertices[i].c, curr_clique);

        if (global_max_profit > before)
        {
            local_max_profit = global_max_profit;
            local_best_clique = global_best_clique;

            MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
            MPI_Accumulate(&local_max_profit, 1, MPI_INT, 0, 0, 1, MPI_INT, MPI_MAX, win);
            MPI_Win_unlock(0, win);
        }
    }

    MPI_Win_free(&win);

    // every rank gets absolute max profit of whole graph
    int absolute_max = 0;
    MPI_Allreduce(&local_max_profit, &absolute_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    int winning_rank = (local_max_profit == absolute_max && !local_best_clique.empty()) ? rank : size;
    int actual_winner = size;
    // every rank gets gets to know the winner rank
    MPI_Allreduce(&winning_rank, &actual_winner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    // winner writes
    if (rank == actual_winner)
        writeOutput(outfile, absolute_max, local_best_clique);
}

void masterWorker(const string &outfile, int rank, int size)
{
    int local_P_max = 0;
    vector<int> local_best_clique;

    int shared_global_max = 0;
    MPI_Win win;
    MPI_Win_create(&shared_global_max, sizeof(int), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    if (rank == 0)
    {
        // master: gives vertices to workers dynamically
        int next_vertex = 0;
        int active_workers = size - 1;

        while (active_workers > 0)
        {
            int requesting_worker_rank;
            MPI_Recv(&requesting_worker_rank, 1, MPI_INT, MPI_ANY_SOURCE, TAG_REQUEST, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            int task = (next_vertex < N) ? next_vertex++ : STOP_SIGNAL;
            if (task == STOP_SIGNAL)
                active_workers--;

            MPI_Send(&task, 1, MPI_INT, requesting_worker_rank, TAG_TASK, MPI_COMM_WORLD);
        }
    }
    else
    {
        // wirker: request tasks until stop signal
        while (true)
        {
            MPI_Send(&rank, 1, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);

            int i;
            MPI_Recv(&i, 1, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            if (i == STOP_SIGNAL)
                break;

            int current_global_max = 0;
            MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
            MPI_Get(&current_global_max, 1, MPI_INT, 0, 0, 1, MPI_INT, win);
            MPI_Win_unlock(0, win);

            global_max_profit = (current_global_max > global_max_profit) ? current_global_max : global_max_profit;

            if (vertices[i].c > B)
                continue;

            if (vertices[i].p > local_P_max)
            {
                local_P_max = vertices[i].p;
                local_best_clique = {i};
            }

            if (global_max_profit > local_P_max)
                global_best_clique.clear();
            else
                global_best_clique = local_best_clique;

            vector<int> initial_cand;
            for (int j = N - 1; j > i; --j)
                if (adjMatrix[i][j])
                    initial_cand.push_back(j);

            int before = global_max_profit;
            vector<int> curr_clique = {i};
            findClique(initial_cand, vertices[i].p, vertices[i].c, curr_clique);

            if (global_max_profit > before)
            {
                local_P_max = global_max_profit;
                local_best_clique = global_best_clique;

                MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
                MPI_Accumulate(&local_P_max, 1, MPI_INT, 0, 0, 1, MPI_INT, MPI_MAX, win);
                MPI_Win_unlock(0, win);
            }
        }
    }

    MPI_Win_free(&win);

    int absolute_max = 0;
    MPI_Allreduce(&local_P_max, &absolute_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    int winning_rank = (local_P_max == absolute_max && !local_best_clique.empty()) ? rank : size;
    int actual_winner = size;
    MPI_Allreduce(&winning_rank, &actual_winner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (rank == actual_winner)
        writeOutput(outfile, absolute_max, local_best_clique);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3)
    {
        if (rank == 0)
            cerr << "Use: mpirun -np <N> ./main <input> <output>\n";
        MPI_Finalize();
        return 1;
    }

    if (!constructGraph(argv[1]))
    {
        MPI_Finalize();
        return 1;
    }

    if (size == 1 || density == 1.0 ||N <= 100 || (density < 0.55 && N <= 200) || (density < 0.25 && N <= 1000))
        singleRank(argv[2], rank, size);
    else if (size < 4)
        roundRobin(argv[2], rank, size);
    else
        masterWorker(argv[2], rank, size);

    MPI_Finalize();
    return 0;
}
