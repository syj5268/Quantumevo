#include "util.h"
#include "cuddInt.h"
#include "math.h"
#include "string.h"

/*
 * Evolved CUDD variable reordering heuristic:
 *  - native sift pass
 *  - compact annealing-like multi-start perturbation on the active interval
 *  - best-order snapshot/restore semantics
 *
 * The routine respects the active [lower, upper] level range and returns
 * 1 on success, 0 on OOM/failure.
 */

#define EH_BETA            0.60
#define EH_ALPHA           0.90
#define EH_STOP_TEMP       1.0
#define EH_MAXGEN_RATIO    12.0
#define EH_MAX_ROUNDS      4
#define EH_PERTURB_BUDGET  24
#define EH_MIN_TEMP_FRACT  0.0005

static DdNode **g_func_outputs = NULL;
static int g_func_n_outputs = 0;

void Cudd_SetFuncOutputs(DdManager *dd, DdNode **nodes, int n)
{
    (void)dd;
    g_func_outputs = nodes;
    g_func_n_outputs = n;
}

void Cudd_ClearFuncOutputs(DdManager *dd)
{
    (void)dd;
    g_func_outputs = NULL;
    g_func_n_outputs = 0;
}

static int copyCurrentOrder(DdManager *table, int *array, int lower, int upper);
static int restoreOrderExact(DdManager *table, int *array, int lower, int upper);
static int restoreBestOrderSnapshot(DdManager *table, int *bestOrder, int lower, int upper);
static void freeMoveList(DdManager *table, Move *moves);
static int executeSiftVariable(DdManager *table, int lvl, int lower, int upper, int *curBestSize, int *curBestAtVarIndex);
static int evaluateCurrentSize(DdManager *table);
static int orderRangeSignature(DdManager *table, int lower, int upper);
static int compareOrdersByLocalPressure(DdManager *table, int lvlA, int lvlB);
static int gentlePerturbation(DdManager *table, int lower, int upper, int roundBudget);
static int reinforceHeavyFront(DdManager *table, int lower, int upper);
static int compactAdjacentImprovement(DdManager *table, int lower, int upper);

static void
freeMoveList(
  DdManager *table,
  Move *moves)
{
    Move *m = moves;
    while (m != NULL && m != (Move *)CUDD_OUT_OF_MEM) {
        Move *n = m->next;
        cuddDeallocMove(table, m);
        m = n;
    }
}

static int
evaluateCurrentSize(
  DdManager *table)
{
    return (int)(table->keys - table->isolated);
}

static int
copyCurrentOrder(
  DdManager *table,
  int *array,
  int lower,
  int upper)
{
    int i;
    int nvars = upper - lower + 1;

    for (i = 0; i < nvars; i++) {
        array[i] = table->invperm[lower + i];
    }
    return 1;
}

static int
restoreOrderExact(
  DdManager *table,
  int *array,
  int lower,
  int upper)
{
    int i;
    int nvars = upper - lower + 1;

    for (i = 0; i < nvars; i++) {
        int var = array[i];
        int cur = table->perm[var];
        int tgt = lower + i;

        while (cur > tgt) {
            int size = cuddSwapInPlace(table, cur - 1, cur);
            if (size == 0) return 0;
            cur--;
        }
        while (cur < tgt) {
            int size = cuddSwapInPlace(table, cur, cur + 1);
            if (size == 0) return 0;
            cur++;
        }
    }
    return 1;
}

static int
restoreBestOrderSnapshot(
  DdManager *table,
  int *bestOrder,
  int lower,
  int upper)
{
    return restoreOrderExact(table, bestOrder, lower, upper);
}

static int
orderRangeSignature(
  DdManager *table,
  int lower,
  int upper)
{
    int i;
    unsigned int h = 2166136261u;
    for (i = lower; i <= upper; i++) {
        unsigned int v = (unsigned int)table->invperm[i];
        h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    }
    return (int)(h & 0x7fffffff);
}

static int
compareOrdersByLocalPressure(
  DdManager *table,
  int lvlA,
  int lvlB)
{
    int varA = table->invperm[lvlA];
    int varB = table->invperm[lvlB];
    int keyA = table->subtables[lvlA].keys;
    int keyB = table->subtables[lvlB].keys;
    int scoreA = keyA;
    int scoreB = keyB;

    if (table->subtables[lvlA].bindVar) scoreA += 1000000;
    if (table->subtables[lvlB].bindVar) scoreB += 1000000;

    if (g_func_outputs != NULL && g_func_n_outputs > 0) {
        int k;
        for (k = 0; k < g_func_n_outputs; k++) {
            if (g_func_outputs[k] == NULL) continue;
            if (cuddTestInteract(table, varA, varB)) {
                scoreA += 5;
                scoreB += 5;
            }
        }
    }

    if (scoreA != scoreB) return (scoreA > scoreB) ? 1 : -1;
    return (varA < varB) ? -1 : (varA > varB);
}

static int
compactAdjacentImprovement(
  DdManager *table,
  int lower,
  int upper)
{
    int changed = 0;
    int progress = 1;

    while (progress) {
        int lvl;
        progress = 0;
        for (lvl = lower; lvl < upper; lvl++) {
            int curSize;
            if (table->ddTotalNumberSwapping >= table->siftMaxSwap) return 1;
            if (table->subtables[lvl].bindVar || table->subtables[lvl + 1].bindVar) continue;

            if (compareOrdersByLocalPressure(table, lvl, lvl + 1) > 0) {
                curSize = cuddSwapInPlace(table, lvl, lvl + 1);
                if (curSize == 0) return 0;
                changed = 1;
                progress = 1;
            }
        }
    }
    return changed ? 1 : 1;
}

static int
reinforceHeavyFront(
  DdManager *table,
  int lower,
  int upper)
{
    int i, j;
    int n = upper - lower + 1;
    IndexKey *keys;
    int changed = 0;

    keys = ALLOC(IndexKey, n);
    if (keys == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    for (i = 0; i < n; i++) {
        int lvl = lower + i;
        keys[i].index = table->invperm[lvl];
        keys[i].keys = table->subtables[lvl].keys + (table->subtables[lvl].bindVar ? 1000000 : 0);
        if (g_func_outputs != NULL && g_func_n_outputs > 0) {
            int k;
            for (k = 0; k < g_func_n_outputs; k++) {
                if (g_func_outputs[k] != NULL && cuddTestInteract(table, keys[i].index, table->invperm[lower])) {
                    keys[i].keys += 2;
                }
            }
        }
    }

    for (i = 0; i < n - 1; i++) {
        for (j = i + 1; j < n; j++) {
            if (keys[j].keys > keys[i].keys) {
                IndexKey tmp = keys[i];
                keys[i] = keys[j];
                keys[j] = tmp;
            }
        }
    }

    for (i = 0; i < n; i++) {
        int targetLvl = lower + i;
        int var = keys[i].index;
        int cur = table->perm[var];

        if (cur < lower || cur > upper) continue;
        while (cur > targetLvl) {
            int size;
            if (table->subtables[cur - 1].bindVar || table->subtables[cur].bindVar) break;
            size = cuddSwapInPlace(table, cur - 1, cur);
            if (size == 0) {
                FREE(keys);
                return 0;
            }
            changed = 1;
            cur--;
        }
    }

    FREE(keys);
    return changed ? 1 : 1;
}

static int
executeSiftVariable(
  DdManager *table,
  int lvl,
  int lower,
  int upper,
  int *curBestSize,
  int *curBestAtVarIndex)
{
    int var = table->invperm[lvl];
    int initSize = evaluateCurrentSize(table);
    Move *up, *inv, *down, *tail, *m;
    int res;

    (void)curBestAtVarIndex;

    if (table->subtables[lvl].bindVar) return 1;

    up = ddSiftingUp(table, lvl, lower);
    if (up == (Move *)CUDD_OUT_OF_MEM) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }
    inv = ddUndoMoves(table, up);
    freeMoveList(table, up);
    if (inv == (Move *)CUDD_OUT_OF_MEM) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    down = ddSiftingDown(table, lvl, upper);
    if (down == (Move *)CUDD_OUT_OF_MEM) {
        freeMoveList(table, inv);
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    tail = down;
    if (tail != NULL) {
        while (tail->next != NULL) tail = tail->next;
        tail->next = inv;
    } else {
        down = inv;
    }

    res = ddSiftingBackward(table, initSize, down);
    freeMoveList(table, down);
    if (!res) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    if (*curBestSize > evaluateCurrentSize(table)) {
        *curBestSize = evaluateCurrentSize(table);
    }
    (void)var;
    return 1;
}

static int
gentlePerturbation(
  DdManager *table,
  int lower,
  int upper,
  int roundBudget)
{
    int n = upper - lower + 1;
    int t, moves = 0;

    for (t = 0; t < roundBudget && moves < EH_PERTURB_BUDGET; t++) {
        int a = lower + (int)(Cudd_Random(table) % (unsigned long)n);
        int b = lower + (int)(Cudd_Random(table) % (unsigned long)n);
        int va, vb, ca, cb;

        if (a == b) continue;
        if (a > b) {
            int tmp = a; a = b; b = tmp;
        }
        if (a < lower || b > upper) continue;
        if (table->subtables[a].bindVar || table->subtables[b].bindVar) continue;

        va = table->invperm[a];
        vb = table->invperm[b];
        ca = table->subtables[a].keys;
        cb = table->subtables[b].keys;

        if (cuddTestInteract(table, va, vb) || ca != cb || ((Cudd_Random(table) & 1ul) != 0)) {
            int s = cuddSwapInPlace(table, a, a + 1);
            if (s == 0) return 0;
            moves++;
            if (moves >= EH_PERTURB_BUDGET) break;
            if (a + 1 < b && !table->subtables[a + 1].bindVar) {
                s = cuddSwapInPlace(table, a + 1, a + 2);
                if (s == 0) return 0;
                moves++;
            }
        }
    }
    return 1;
}

int
cuddFunc(
  DdManager *table,
  int lower,
  int upper)
{
    int nvars;
    int *bestOrder = NULL;
    int bestSize;
    int curSize;
    int round, gen, maxGen;
    double temp, newTemp;
    int improved;

    if (lower >= upper) return 1;
    if (lower < 0 || upper >= table->size || lower > upper) return 0;

    nvars = upper - lower + 1;
    bestOrder = ALLOC(int, nvars);
    if (bestOrder == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    if (!copyCurrentOrder(table, bestOrder, lower, upper)) {
        FREE(bestOrder);
        return 0;
    }

    if (!cuddSifting(table, lower, upper)) {
        FREE(bestOrder);
        return 0;
    }

    bestSize = evaluateCurrentSize(table);
    curSize = bestSize;
    copyCurrentOrder(table, bestOrder, lower, upper);

    temp = EH_BETA * (double)ddMax(1, bestSize);
    if (temp < 1.0) temp = 1.0;
    maxGen = (int)(EH_MAXGEN_RATIO * (double)nvars);
    if (maxGen < 1) maxGen = 1;

    for (round = 0; round < EH_MAX_ROUNDS; round++) {
        int signatureBefore = orderRangeSignature(table, lower, upper);

        improved = 0;

        if (!gentlePerturbation(table, lower, upper, 2 + round)) {
            FREE(bestOrder);
            return 0;
        }
        if (!reinforceHeavyFront(table, lower, upper)) {
            FREE(bestOrder);
            return 0;
        }
        if (!compactAdjacentImprovement(table, lower, upper)) {
            FREE(bestOrder);
            return 0;
        }

        for (gen = 0; gen < maxGen; gen++) {
            int lvl, localBest = bestSize;
            int aliveBefore = evaluateCurrentSize(table);

            if (table->ddTotalNumberSwapping >= table->siftMaxSwap) break;
            if (table->timeLimit && util_cpu_time() - table->startTime > table->timeLimit) break;
            if (table->terminationCallback != NULL && table->terminationCallback(table->tcbArg)) break;

            lvl = lower + (int)(Cudd_Random(table) % (unsigned long)nvars);
            if (table->subtables[lvl].bindVar) continue;

            if (!executeSiftVariable(table, lvl, lower, upper, &localBest, NULL)) {
                FREE(bestOrder);
                return 0;
            }
            curSize = evaluateCurrentSize(table);
            if (curSize < bestSize) {
                bestSize = curSize;
                copyCurrentOrder(table, bestOrder, lower, upper);
                improved = 1;
            }

            if ((int)(Cudd_Random(table) & 7ul) == 0) {
                int lvl2 = lower + (int)(Cudd_Random(table) % (unsigned long)nvars);
                if (lvl2 != lvl && !table->subtables[lvl2].bindVar) {
                    if (!executeSiftVariable(table, lvl2, lower, upper, &localBest, NULL)) {
                        FREE(bestOrder);
                        return 0;
                    }
                    curSize = evaluateCurrentSize(table);
                    if (curSize < bestSize) {
                        bestSize = curSize;
                        copyCurrentOrder(table, bestOrder, lower, upper);
                        improved = 1;
                    }
                }
            }

            if (aliveBefore == curSize && !improved) {
                double coin = (double)(Cudd_Random(table) / 2147483561.0);
                if (coin < EH_MIN_TEMP_FRACT || temp <= EH_STOP_TEMP) break;
            }
        }

        newTemp = EH_ALPHA * temp;
        if (newTemp < 1.0) newTemp = 1.0;
        temp = newTemp;

        if (!improved && signatureBefore == orderRangeSignature(table, lower, upper)) {
            break;
        }
    }

    if (!restoreBestOrderSnapshot(table, bestOrder, lower, upper)) {
        FREE(bestOrder);
        return 0;
    }

    FREE(bestOrder);
    return 1;
}
