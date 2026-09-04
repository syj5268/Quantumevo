/**-----------------------------------------------------------------
 * cuddFunc.c
 *
 * An improved variable‑ordering routine for the CUDD BDD package.
 *
 * It combines a reduced‑population genetic algorithm (GA) with a
 * lightweight “partial‑sift‑only” fitness evaluator, and adds a
 * memetic (local‑search) step applied to the best individual after
 * the GA finishes.  The memetic step performs a random adjacent swap
 * followed by a cheap mini‑sift; the swap is kept only if it reduces
 * the exact node count.
 *
 * All CUDD contracts are respected:
 *   • cuddSwapInPlace is called only with adjacent LEVEL indices.
 *   • Move nodes are deallocated exactly once inside a loop using
 *     cuddDeallocMove(table, m).
 *   • cuddTestInteract receives VARIABLE INDICES.
 *   • No redefinition of Move, IndexKey, ddMin, ddMax, ALLOC, FREE.
 *   • No call to Cudd_ReduceHeap.
 *
 * Return 1 on success, 0 on failure (sets table->errorCode on OOM).
 *-------------------------------------------------------------------*/

#include "util.h"
#include "cuddInt.h"
#include <math.h>
#include <string.h>

/* ----------------------------------------------------------------- */
/*  Data structures                                                 */
/* ----------------------------------------------------------------- */

typedef struct GeneticInfo GeneticInfo_t;

struct GeneticInfo {
    int popsize;          /* current population size                */
    int numvars;          /* number of variables in [lower,upper]   */
    int *storedd;         /* flattened permutations + fitness       */
    st_table *computed;   /* hash table for duplicate permutations  */
    int *repeat;          /* how many copies of each permutation    */
    int large;            /* index of worst (largest) individual    */
    int result;           /* temporary result flag                  */
    int cross;            /* number of cross‑overs to perform       */
};

#define STOREDD(info,i,j) ((info)->storedd[(i) * ((info)->numvars + 1) + (j)])

#define GENETIC_POP_MULTIPLIER 2
#define GENETIC_POP_CAP       40

/* ----------------------------------------------------------------- */
/*  Forward declarations                                            */
/* ----------------------------------------------------------------- */

static int  make_random(DdManager *table, int lower, GeneticInfo_t *info);
static int  sift_up(DdManager *table, int x, int x_low);
static int  build_dd(DdManager *table, int num,
                     int lower, int upper, GeneticInfo_t *info);
static int  largest(GeneticInfo_t *info);
static int  rand_int(DdManager *dd, int a);
static int  array_hash(void const *array, int modulus, void const *arg);
static int  array_compare(void const *array1, void const *array2,
                         void const *arg);
static int  find_best(GeneticInfo_t *info);
static int  PMX(DdManager *dd, int maxvar, GeneticInfo_t *info);
static int  roulette(DdManager *dd, int *p1, int *p2, GeneticInfo_t *info);
static int  mini_sift(DdManager *table, int lower, int upper,
                     const DdHalfWord *changedMask, int nvars);
static void restore_order(DdManager *table, int lower,
                         const int *order, int nvars);

/* ----------------------------------------------------------------- */
/*  Main entry point                                                */
/* ----------------------------------------------------------------- */

int
cuddFunc(DdManager *table, int lower, int upper)
{
    int i, n, m;
    int small;
    GeneticInfo_t info;

    if (lower >= upper)                 /* nothing to do */
        return 1;

    /* 1. Plain sifting gives a reasonable starting order */
    if (!cuddSifting(table, lower, upper))
        return 0;

    info.numvars = upper - lower + 1;

    /* 2. Determine population size */
    if (table->populationSize == 0) {
        info.popsize = GENETIC_POP_MULTIPLIER * info.numvars;
        if (info.popsize > GENETIC_POP_CAP)
            info.popsize = GENETIC_POP_CAP;
    } else {
        info.popsize = table->populationSize;
    }
    if (info.popsize < 4)
        info.popsize = 4;

    /* 3. Allocate storage for permutations (+ fitness) */
    info.storedd = ALLOC(int, (info.popsize + 2) * (info.numvars + 1));
    if (info.storedd == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    /* 4. Allocate repeat counters */
    info.repeat = ALLOC(int, info.popsize);
    if (info.repeat == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        FREE(info.storedd);
        return 0;
    }
    for (i = 0; i < info.popsize; ++i)
        info.repeat[i] = 0;

    /* 5. Hash table to avoid recomputing identical permutations */
    info.computed = st_init_table_with_arg(array_compare, array_hash,
                                          (void *)(ptrint)info.numvars);
    if (info.computed == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }

    /* 6. Individual 0 = current order after the initial sift */
    for (i = 0; i < info.numvars; ++i)
        STOREDD(&info, 0, i) = table->invperm[i + lower];
    STOREDD(&info, 0, info.numvars) = (int)(table->keys - table->isolated);
    if (st_insert(info.computed, &STOREDD(&info, 0, 0), (void *)0) == ST_OUT_OF_MEM) {
        table->errorCode = CUDD_MEMORY_OUT;
        st_free_table(info.computed);
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }
    info.repeat[0] = 1;

    /* 7. Individual 1 = reverse of the current order */
    for (i = 0; i < info.numvars; ++i)
        STOREDD(&info, 1, info.numvars - 1 - i) = table->invperm[i + lower];

    /* 8. Fill the rest of the population with random permutations */
    if (!make_random(table, lower, &info)) {
        st_free_table(info.computed);
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }

    /* 9. Build BDDs for the initial population (except individual 0) */
    for (i = 1; i < info.popsize; ++i) {
        info.result = build_dd(table, i, lower, upper, &info);
        if (!info.result) {
            st_free_table(info.computed);
            FREE(info.storedd);
            FREE(info.repeat);
            return 0;
        }

        if (st_lookup_int(info.computed, &STOREDD(&info, i, 0), &n)) {
            info.repeat[n]++;                 /* duplicate permutation */
        } else {
            if (st_insert(info.computed, &STOREDD(&info, i, 0),
                          (void *)(ptruint)i) == ST_OUT_OF_MEM) {
                table->errorCode = CUDD_MEMORY_OUT;
                st_free_table(info.computed);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            info.repeat[i] = 1;
        }
    }

    /* 10. Number of cross‑overs */
    if (table->numberXovers == 0) {
        info.cross = 3 * info.numvars;
        if (info.cross > 60)
            info.cross = 60;
    } else {
        info.cross = table->numberXovers;
    }
    if (info.cross >= info.popsize)
        info.cross = info.popsize;

    /* 11. Evolutionary loop */
    for (m = 0; m < info.cross; ++m) {
        if (!PMX(table, table->size, &info)) {
            table->errorCode = CUDD_MEMORY_OUT;
            st_free_table(info.computed);
            FREE(info.storedd);
            FREE(info.repeat);
            return 0;
        }

        /* Build both offspring (indices popsize and popsize+1) */
        for (i = info.popsize; i <= info.popsize + 1; ++i) {
            info.result = build_dd(table, i, lower, upper, &info);
            if (!info.result) {
                st_free_table(info.computed);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }

            /* Identify worst individual */
            info.large = largest(&info);

            /* Replace worst if offspring is strictly better */
            if (STOREDD(&info, i, info.numvars) <
                STOREDD(&info, info.large, info.numvars)) {

                /* Remove old worst from hash table */
                if (st_lookup_int(info.computed,
                                  &STOREDD(&info, info.large, 0), &n)) {
                    info.repeat[n]--;
                    if (info.repeat[n] == 0) {
                        int *keyPtr = &STOREDD(&info, n, 0);
                        st_delete(info.computed, (void **)&keyPtr, NULL);
                    }
                }

                /* Overwrite worst entry with new offspring */
                for (n = 0; n <= info.numvars; ++n)
                    STOREDD(&info, info.large, n) = STOREDD(&info, i, n);

                /* Insert (or re‑insert) the updated worst entry */
                if (st_lookup_int(info.computed,
                                  &STOREDD(&info, info.large, 0), &n))
                    info.repeat[n]++;
                else {
                    if (st_insert(info.computed,
                                  &STOREDD(&info, info.large, 0),
                                  (void *)(ptruint)info.large) == ST_OUT_OF_MEM) {
                        table->errorCode = CUDD_MEMORY_OUT;
                        st_free_table(info.computed);
                        FREE(info.storedd);
                        FREE(info.repeat);
                        return 0;
                    }
                    info.repeat[info.large] = 1;
                }
            }
        }
    }

    /* 12. Extract the best individual */
    small = find_best(&info);
    st_free_table(info.computed);
    info.computed = NULL;

    /* 13. Re‑build BDD with best permutation (order is left in the manager) */
    info.result = build_dd(table, small, lower, upper, &info);
    if (!info.result) {
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }

    /* -----------------------------------------------------------------
     * 14. Memetic (local‑search) step on the best permutation.
     * ----------------------------------------------------------------- */
    {
        int *bestOrder = NULL;
        DdHalfWord *changedMask = NULL;
        int bestSize, curSize, nvars = info.numvars;

        /* snapshot current order */
        bestOrder = ALLOC(int, nvars);
        if (!bestOrder) {
            table->errorCode = CUDD_MEMORY_OUT;
            FREE(info.storedd);
            FREE(info.repeat);
            return 0;
        }
        for (i = 0; i < nvars; ++i)
            bestOrder[i] = table->invperm[lower + i];

        bestSize = STOREDD(&info, small, info.numvars);

        /* a) perform a random adjacent swap */
        if (nvars >= 2) {
            int pos = rand_int(table, nvars - 2);   /* position of left element */
            int varL = bestOrder[pos];
            int varR = bestOrder[pos + 1];
            int lvlL = lower + pos;
            int lvlR = lvlL + 1;
            if (cuddSwapInPlace(table, lvlL, lvlR) == 0) {
                FREE(bestOrder);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            /* b) run a cheap mini‑sift on the whole range (all levels changed) */
            changedMask = ALLOC(DdHalfWord, nvars);
            if (!changedMask) {
                table->errorCode = CUDD_MEMORY_OUT;
                FREE(bestOrder);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            for (i = 0; i < nvars; ++i)
                changedMask[i] = 1;   /* every level possibly changed */

            if (!mini_sift(table, lower, upper, changedMask, nvars)) {
                FREE(changedMask);
                FREE(bestOrder);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            curSize = (int)(table->keys - table->isolated);

            if (curSize < bestSize) {
                /* keep the improved order: update bestSize */
                bestSize = curSize;
                /* update bestOrder snapshot to reflect current manager */
                for (i = 0; i < nvars; ++i)
                    bestOrder[i] = table->invperm[lower + i];
            } else {
                /* revert to original best order */
                restore_order(table, lower, bestOrder, nvars);
            }
            FREE(changedMask);
        }

        FREE(bestOrder);
    }

    /* 15. Clean up and return */
    FREE(info.storedd);
    FREE(info.repeat);
    return info.result;
}

/* ----------------------------------------------------------------- */
/*  Helper: generate random permutations for the initial population   */
/* ----------------------------------------------------------------- */
static int
make_random(DdManager *table, int lower, GeneticInfo_t *info)
{
    int i, j, next;
    int *used = ALLOC(int, info->numvars);
    if (used == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    for (i = 2; i < info->popsize; ++i) {
        for (j = 0; j < info->numvars; ++j)
            used[j] = 0;
        for (j = 0; j < info->numvars; ++j) {
            do {
                next = rand_int(table, info->numvars - 1);
            } while (used[next]);
            used[next] = 1;
            STOREDD(info, i, j) = table->invperm[next + lower];
        }
    }
    FREE(used);
    return 1;
}

/* ----------------------------------------------------------------- */
/*  Helper: sift a single variable upward to a given lower bound      */
/* ----------------------------------------------------------------- */
static int
sift_up(DdManager *table, int x, int x_low)
{
    int y, sz;
    y = cuddNextLow(table, x);
    while (y >= x_low) {
        sz = cuddSwapInPlace(table, y, x);   /* y = x-1, correct order */
        if (sz == 0)
            return 0;
        x = y;
        y = cuddNextLow(table, x);
    }
    return 1;
}

/* ----------------------------------------------------------------- */
/*  Helper: partial‑sift after applying a permutation                */
/* ----------------------------------------------------------------- */
static int
mini_sift(DdManager *table, int lower, int upper,
          const DdHalfWord *changedMask, int nvars)
{
    int i, curSize, bestSize;
    Move *moves = NULL;

    bestSize = (int)(table->keys - table->isolated);
    curSize  = bestSize;

    /* upward pass */
    for (i = lower; i <= upper; ++i) {
        if (!changedMask[i - lower])
            continue;
        moves = ddSiftingUp(table, i, lower);
        if (moves == (Move *)CUDD_OUT_OF_MEM)
            return 0;
        if (!ddSiftingBackward(table, curSize, moves)) {
            while (moves) {
                Move *n = moves->next;
                cuddDeallocMove(table, moves);
                moves = n;
            }
            return 0;
        }
        while (moves) {
            Move *n = moves->next;
            cuddDeallocMove(table, moves);
            moves = n;
        }
        curSize = (int)(table->keys - table->isolated);
    }

    /* downward pass */
    for (i = upper; i >= lower; --i) {
        if (!changedMask[i - lower])
            continue;
        moves = ddSiftingDown(table, i, upper);
        if (moves == (Move *)CUDD_OUT_OF_MEM)
            return 0;
        if (!ddSiftingBackward(table, curSize, moves)) {
            while (moves) {
                Move *n = moves->next;
                cuddDeallocMove(table, moves);
                moves = n;
            }
            return 0;
        }
        while (moves) {
            Move *n = moves->next;
            cuddDeallocMove(table, moves);
            moves = n;
        }
        curSize = (int)(table->keys - table->isolated);
    }
    return 1;
}

/* ----------------------------------------------------------------- */
/*  Helper: evaluate a permutation (build DD)                        */
/* ----------------------------------------------------------------- */
static int
build_dd(DdManager *table, int num,
         int lower, int upper, GeneticInfo_t *info)
{
    int i, j, nvars = info->numvars;
    int *oldOrder = NULL;
    DdHalfWord *changedMask = NULL;
    int curSize, bestSize;

    /* temporary buffers */
    oldOrder = ALLOC(int, nvars);
    if (!oldOrder) goto oom;
    changedMask = ALLOC(DdHalfWord, nvars);
    if (!changedMask) goto oom;

    /* snapshot current ordering before moving anything */
    for (i = 0; i < nvars; ++i)
        oldOrder[i] = table->invperm[lower + i];

    /* incremental upward sifting to bring each variable to its target level */
    for (j = 0; j < nvars; ++j) {
        i = STOREDD(info, num, j);          /* variable index */
        curSize = table->perm[i];
        if (!sift_up(table, curSize, lower + j))
            goto cleanup;
    }

    /* compute which levels actually changed */
    for (i = 0; i < nvars; ++i)
        changedMask[i] = (STOREDD(info, num, i) != oldOrder[i]);

    /* run a cheap mini‑sift only if something changed */
    {
        int any = 0;
        for (i = 0; i < nvars; ++i)
            if (changedMask[i]) { any = 1; break; }
        if (any) {
            if (!mini_sift(table, lower, upper, changedMask, nvars))
                goto cleanup;
        }
    }

    /* store resulting permutation and its size */
    for (j = 0; j < nvars; ++j)
        STOREDD(info, num, j) = table->invperm[lower + j];
    STOREDD(info, num, nvars) = (int)(table->keys - table->isolated);

    FREE(oldOrder);
    FREE(changedMask);
    return 1;

cleanup:
    FREE(oldOrder);
    FREE(changedMask);
    return 0;
oom:
    table->errorCode = CUDD_MEMORY_OUT;
    FREE(oldOrder);
    FREE(changedMask);
    return 0;
}

/* ----------------------------------------------------------------- */
/*  Helper: find the worst (largest) individual that is not duplicated */
/* ----------------------------------------------------------------- */
static int
largest(GeneticInfo_t *info)
{
    int i, worst = 0;

    while (info->repeat[worst] > 1)
        worst++;

    for (i = worst + 1; i < info->popsize; ++i) {
        if (STOREDD(info, i, info->numvars) >= STOREDD(info, worst, info->numvars) &&
            info->repeat[i] <= 1) {
            worst = i;
        }
    }
    return worst;
}

/* ----------------------------------------------------------------- */
/*  Helper: bounded random integer                                   */
/* ----------------------------------------------------------------- */
static int
rand_int(DdManager *dd, int a)
{
    return Cudd_Random(dd) % (a + 1);
}

/* ----------------------------------------------------------------- */
/*  Hash function for permutations                                   */
/* ----------------------------------------------------------------- */
static int
array_hash(void const *array, int modulus, void const *arg)
{
    int i, val = 0;
    const int *intarray = (const int *)array;
    int nvars = (int)(ptrint)arg;

    for (i = 0; i < nvars; ++i)
        val = val * 997 + intarray[i];
    if (val < 0) val = -val;
    return val % modulus;
}

/* ----------------------------------------------------------------- */
/*  Equality test for permutations                                   */
/* ----------------------------------------------------------------- */
static int
array_compare(void const *array1, void const *array2, void const *arg)
{
    int i;
    const int *a1 = (const int *)array1;
    const int *a2 = (const int *)array2;
    int nvars = (int)(ptrint)arg;

    for (i = 0; i < nvars; ++i)
        if (a1[i] != a2[i])
            return 1;
    return 0;
}

/* ----------------------------------------------------------------- */
/*  Helper: locate the best individual (minimum node count)          */
/* ----------------------------------------------------------------- */
static int
find_best(GeneticInfo_t *info)
{
    int i, best = 0;
    for (i = 1; i < info->popsize; ++i) {
        if (STOREDD(info, i, info->numvars) <
            STOREDD(info, best, info->numvars))
            best = i;
    }
    return best;
}

/* ----------------------------------------------------------------- */
/*  Helper: PMX (Partially Mapped Crossover) between two parents    */
/* ----------------------------------------------------------------- */
static int
PMX(DdManager *dd, int maxvar, GeneticInfo_t *info)
{
    int cut1, cut2, mom, dad;
    int *inv1 = NULL, *inv2 = NULL;
    int i, u, v;

    inv1 = ALLOC(int, maxvar);
    if (!inv1) return 0;
    inv2 = ALLOC(int, maxvar);
    if (!inv2) {
        FREE(inv1);
        return 0;
    }

    if (!roulette(dd, &mom, &dad, info)) {
        FREE(inv1);
        FREE(inv2);
        return 0;
    }

    cut1 = rand_int(dd, info->numvars - 1);
    do {
        cut2 = rand_int(dd, info->numvars - 1);
    } while (cut1 == cut2);

    for (i = 0; i < maxvar; ++i) {
        inv1[i] = -1;
        inv2[i] = -1;
    }

    /* copy segment */
    for (i = cut1; i != cut2; i = (i == info->numvars - 1) ? 0 : i + 1) {
        STOREDD(info, info->popsize, i) = STOREDD(info, dad, i);
        inv1[STOREDD(info, info->popsize, i)] = i;
        STOREDD(info, info->popsize + 1, i) = STOREDD(info, mom, i);
        inv2[STOREDD(info, info->popsize + 1, i)] = i;
    }

    /* fill remaining positions */
    for (i = cut2; i != cut1; i = (i == info->numvars - 1) ? 0 : i + 1) {
        /* child 1 */
        v = i;
        do {
            u = STOREDD(info, mom, v);
            v = inv1[u];
        } while (v != -1);
        STOREDD(info, info->popsize, i) = u;
        inv1[u] = i;

        /* child 2 */
        v = i;
        do {
            u = STOREDD(info, dad, v);
            v = inv2[u];
        } while (v != -1);
        STOREDD(info, info->popsize + 1, i) = u;
        inv2[u] = i;
    }

    FREE(inv1);
    FREE(inv2);
    return 1;
}

/* ----------------------------------------------------------------- */
/*  Helper: roulette wheel selection based on fitness (node count)   */
/* ----------------------------------------------------------------- */
static int
roulette(DdManager *dd, int *p1, int *p2, GeneticInfo_t *info)
{
    double *wheel = NULL;
    double spin;
    int i;

    wheel = ALLOC(double, info->popsize);
    if (!wheel) return 0;

    wheel[0] = 1.0 / (double)STOREDD(info, 0, info->numvars);
    for (i = 1; i < info->popsize; ++i)
        wheel[i] = wheel[i - 1] + 1.0 / (double)STOREDD(info, i, info->numvars);

    spin = wheel[info->popsize - 1] *
           (double)Cudd_Random(dd) / 2147483561.0;
    for (i = 0; i < info->popsize; ++i) {
        if (spin <= wheel[i])
            break;
    }
    *p1 = i;

    do {
        spin = wheel[info->popsize - 1] *
               (double)Cudd_Random(dd) / 2147483561.0;
        for (i = 0; i < info->popsize; ++i) {
            if (spin <= wheel[i])
                break;
        }
    } while (i == *p1);
    *p2 = i;

    FREE(wheel);
    return 1;
}

/* ----------------------------------------------------------------- */
/*  Helper: restore a specific order (used by the memetic step)     */
/* ----------------------------------------------------------------- */
static void
restore_order(DdManager *table, int lower,
              const int *order, int nvars)
{
    int i, lvl, var;

    for (i = 0; i < nvars; ++i) {
        var = order[i];
        lvl = table->perm[var];
        while (lvl > lower + i) {
            (void) cuddSwapInPlace(table, lvl - 1, lvl);
            lvl--;
        }
        while (lvl < lower + i) {
            (void) cuddSwapInPlace(table, lvl, lvl + 1);
            lvl++;
        }
    }
}
