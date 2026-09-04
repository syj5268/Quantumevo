#include "util.h"
#include "cuddInt.h"

typedef struct GeneticInfo GeneticInfo_t;

struct GeneticInfo {
    int popsize;
    int numvars;
    int *storedd;
    st_table *computed;
    int *repeat;
    int large;
    int result;
    int cross;
};

#define STOREDD(info,i,j) ((info)->storedd[(i) * ((info)->numvars + 1) + (j)])
#define GENETIC_POP_MULTIPLIER 2
#define GENETIC_POP_CAP 40

static DdNode **g_func_outputs   = NULL;
static int      g_func_n_outputs = 0;

void Cudd_SetFuncOutputs(DdManager *dd, DdNode **nodes, int n)
{ (void)dd; g_func_outputs = nodes; g_func_n_outputs = n; }

void Cudd_ClearFuncOutputs(DdManager *dd)
{ (void)dd; g_func_outputs = NULL; g_func_n_outputs = 0; }

static int make_random(DdManager *table, int lower, GeneticInfo_t *info);
static int sift_up(DdManager *table, int x, int x_low);
static int build_dd(DdManager *table, int num, int lower, int upper,
    GeneticInfo_t *info);
static int largest(GeneticInfo_t *info);
static int rand_int(DdManager *dd, int a);
static int array_hash(void const *array, int modulus, void const *arg);
static int array_compare(void const *array1, void const *array2,
    void const *arg);
static int find_best(GeneticInfo_t *info);
static int PMX(DdManager *dd, int maxvar, GeneticInfo_t *info);
static int roulette(DdManager *dd, int *p1, int *p2, GeneticInfo_t *info);

int
cuddFunc(
  DdManager *table,
  int lower,
  int upper)
{
    int i, n, m;
    int index;
    int small;
    GeneticInfo_t info;

    if (lower >= upper) return 1;

    if (!cuddSifting(table, lower, upper)) return 0;

    info.numvars = upper - lower + 1;
    if (table->populationSize == 0) {
        info.popsize = GENETIC_POP_MULTIPLIER * info.numvars;
        if (info.popsize > GENETIC_POP_CAP) {
            info.popsize = GENETIC_POP_CAP;
        }
    } else {
        info.popsize = table->populationSize;
    }
    if (info.popsize < 4) info.popsize = 4;

    info.storedd = ALLOC(int, (info.popsize + 2) * (info.numvars + 1));
    if (info.storedd == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    info.repeat = ALLOC(int, info.popsize);
    if (info.repeat == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        FREE(info.storedd);
        return 0;
    }
    for (i = 0; i < info.popsize; ++i) {
        info.repeat[i] = 0;
    }

    info.computed = st_init_table_with_arg(array_compare, array_hash,
        (void *)(ptrint)info.numvars);
    if (info.computed == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }

    for (i = 0; i < info.numvars; ++i) {
        STOREDD(&info, 0, i) = table->invperm[i + lower];
    }
    STOREDD(&info, 0, info.numvars) = (int)(table->keys - table->isolated);

    if (st_insert(info.computed, &STOREDD(&info, 0, 0), (void *)0) == ST_OUT_OF_MEM) {
        table->errorCode = CUDD_MEMORY_OUT;
        st_free_table(info.computed);
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }
    info.repeat[0]++;

    for (i = 0; i < info.numvars; ++i) {
        STOREDD(&info, 1, info.numvars - 1 - i) = table->invperm[i + lower];
    }

    if (!make_random(table, lower, &info)) {
        st_free_table(info.computed);
        FREE(info.storedd);
        FREE(info.repeat);
        return 0;
    }

    for (i = 1; i < info.popsize; ++i) {
        info.result = build_dd(table, i, lower, upper, &info);
        if (!info.result) {
            st_free_table(info.computed);
            FREE(info.storedd);
            FREE(info.repeat);
            return 0;
        }
        if (st_lookup_int(info.computed, &STOREDD(&info, i, 0), &index)) {
            info.repeat[index]++;
        } else {
            if (st_insert(info.computed, &STOREDD(&info, i, 0),
                    (void *)(ptruint)i) == ST_OUT_OF_MEM) {
                table->errorCode = CUDD_MEMORY_OUT;
                st_free_table(info.computed);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            info.repeat[i]++;
        }
    }

    if (table->numberXovers == 0) {
        info.cross = 3 * info.numvars;
        if (info.cross > 60) {
            info.cross = 60;
        }
    } else {
        info.cross = table->numberXovers;
    }
    if (info.cross >= info.popsize) {
        info.cross = info.popsize;
    }

    for (m = 0; m < info.cross; ++m) {
        if (!PMX(table, table->size, &info)) {
            table->errorCode = CUDD_MEMORY_OUT;
            st_free_table(info.computed);
            FREE(info.storedd);
            FREE(info.repeat);
            return 0;
        }
        for (i = info.popsize; i <= info.popsize + 1; ++i) {
            info.result = build_dd(table, i, lower, upper, &info);
            if (!info.result) {
                st_free_table(info.computed);
                FREE(info.storedd);
                FREE(info.repeat);
                return 0;
            }
            info.large = largest(&info);
            if (STOREDD(&info, i, info.numvars) <
                STOREDD(&info, info.large, info.numvars)) {
                info.result = st_lookup_int(info.computed,
                    &STOREDD(&info, info.large, 0), &index);
                if (!info.result) {
                    st_free_table(info.computed);
                    FREE(info.storedd);
                    FREE(info.repeat);
                    return 0;
                }
                info.repeat[index]--;
                if (info.repeat[index] == 0) {
                    int *pointer = &STOREDD(&info, index, 0);
                    info.result = st_delete(info.computed, (void **)&pointer, NULL);
                    if (!info.result) {
                        st_free_table(info.computed);
                        FREE(info.storedd);
                        FREE(info.repeat);
                        return 0;
                    }
                }
                for (n = 0; n <= info.numvars; ++n) {
                    STOREDD(&info, info.large, n) = STOREDD(&info, i, n);
                }
                if (st_lookup_int(info.computed, &STOREDD(&info, info.large, 0), &index)) {
                    info.repeat[index]++;
                } else {
                    if (st_insert(info.computed, &STOREDD(&info, info.large, 0),
                            (void *)(ptruint)info.large) == ST_OUT_OF_MEM) {
                        table->errorCode = CUDD_MEMORY_OUT;
                        st_free_table(info.computed);
                        FREE(info.storedd);
                        FREE(info.repeat);
                        return 0;
                    }
                    info.repeat[info.large]++;
                }
            }
        }
    }

    small = find_best(&info);
    st_free_table(info.computed);
    info.computed = NULL;
    info.result = build_dd(table, small, lower, upper, &info);
    FREE(info.storedd);
    FREE(info.repeat);
    return info.result;
}

static int
make_random(
  DdManager *table,
  int lower,
  GeneticInfo_t *info)
{
    int i, j;
    int *used;
    int next;

    used = ALLOC(int, info->numvars);
    if (used == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    for (i = 2; i < info->popsize; ++i) {
        for (j = 0; j < info->numvars; ++j) {
            used[j] = 0;
        }
        for (j = 0; j < info->numvars; ++j) {
            do {
                next = rand_int(table, info->numvars - 1);
            } while (used[next] != 0);
            used[next] = 1;
            STOREDD(info, i, j) = table->invperm[next + lower];
        }
    }

    FREE(used);
    return 1;
}

static int
sift_up(
  DdManager *table,
  int x,
  int x_low)
{
    int y;
    int size;

    y = cuddNextLow(table, x);
    while (y >= x_low) {
        size = cuddSwapInPlace(table, y, x);
        if (size == 0) {
            return 0;
        }
        x = y;
        y = cuddNextLow(table, x);
    }
    return 1;
}

static int
build_dd(
  DdManager *table,
  int num,
  int lower,
  int upper,
  GeneticInfo_t *info)
{
    int i, j;
    int position;
    int index;
    int limit;
    int size;

    if (info->computed &&
        st_lookup_int(info->computed, &STOREDD(info, num, 0), &index)) {
        STOREDD(info, num, info->numvars) = STOREDD(info, index, info->numvars);
        return 1;
    }

    limit = 20 * STOREDD(info, 0, info->numvars);

    for (j = 0; j < info->numvars; ++j) {
        i = STOREDD(info, num, j);
        position = table->perm[i];
        info->result = sift_up(table, position, j + lower);
        if (!info->result) return 0;
        size = (int)(table->keys - table->isolated);
        if (size > limit) break;
    }

    info->result = cuddSifting(table, lower, upper);
    if (!info->result) return 0;

    for (j = 0; j < info->numvars; ++j) {
        STOREDD(info, num, j) = table->invperm[lower + j];
    }
    STOREDD(info, num, info->numvars) = (int)(table->keys - table->isolated);
    return 1;
}

static int
largest(GeneticInfo_t *info)
{
    int i;
    int big;

    big = 0;
    while (info->repeat[big] > 1) big++;
    for (i = big + 1; i < info->popsize; ++i) {
        if (STOREDD(info, i, info->numvars) >=
            STOREDD(info, big, info->numvars) &&
            info->repeat[i] <= 1) {
            big = i;
        }
    }
    return big;
}

static int
rand_int(
  DdManager *dd,
  int a)
{
    return Cudd_Random(dd) % (a + 1);
}

static int
array_hash(
  void const *array,
  int modulus,
  void const *arg)
{
    int val = 0;
    int i;
    int const *intarray = (int const *)array;
    int const numvars = (int const)(ptrint const)arg;

    for (i = 0; i < numvars; ++i) {
        val = val * 997 + intarray[i];
    }
    return ((val < 0) ? -val : val) % modulus;
}

static int
array_compare(
  void const *array1,
  void const *array2,
  void const *arg)
{
    int i;
    int const *intarray1 = (int const *)array1;
    int const *intarray2 = (int const *)array2;
    int const numvars = (int const)(ptrint const)arg;

    for (i = 0; i < numvars; ++i) {
        if (intarray1[i] != intarray2[i]) return 1;
    }
    return 0;
}

static int
find_best(GeneticInfo_t *info)
{
    int i;
    int small;

    small = 0;
    for (i = 1; i < info->popsize; ++i) {
        if (STOREDD(info, i, info->numvars) <
            STOREDD(info, small, info->numvars)) {
            small = i;
        }
    }
    return small;
}

static int
PMX(
  DdManager *dd,
  int maxvar,
  GeneticInfo_t *info)
{
    int cut1, cut2;
    int mom, dad;
    int *inv1;
    int *inv2;
    int i;
    int u, v;

    inv1 = ALLOC(int, maxvar);
    if (inv1 == NULL) {
        return 0;
    }
    inv2 = ALLOC(int, maxvar);
    if (inv2 == NULL) {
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

    for (i = cut1; i != cut2; i = (i == info->numvars - 1) ? 0 : i + 1) {
        STOREDD(info, info->popsize, i) = STOREDD(info, dad, i);
        inv1[STOREDD(info, info->popsize, i)] = i;
        STOREDD(info, info->popsize + 1, i) = STOREDD(info, mom, i);
        inv2[STOREDD(info, info->popsize + 1, i)] = i;
    }

    for (i = cut2; i != cut1; i = (i == info->numvars - 1) ? 0 : i + 1) {
        v = i;
        do {
            u = STOREDD(info, mom, v);
            v = inv1[u];
        } while (v != -1);
        STOREDD(info, info->popsize, i) = u;
        inv1[u] = i;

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

static int
roulette(
  DdManager *dd,
  int *p1,
  int *p2,
  GeneticInfo_t *info)
{
    double *wheel;
    double spin;
    int i;

    wheel = ALLOC(double, info->popsize);
    if (wheel == NULL) {
        return 0;
    }

    wheel[0] = 1.0 / (double)STOREDD(info, 0, info->numvars);
    for (i = 1; i < info->popsize; ++i) {
        wheel[i] = wheel[i - 1] + 1.0 / (double)STOREDD(info, i, info->numvars);
    }

    spin = wheel[info->popsize - 1] * (double)Cudd_Random(dd) / 2147483561.0;
    for (i = 0; i < info->popsize; ++i) {
        if (spin <= wheel[i]) break;
    }
    *p1 = i;

    do {
        spin = wheel[info->popsize - 1] * (double)Cudd_Random(dd) / 2147483561.0;
        for (i = 0; i < info->popsize; ++i) {
            if (spin <= wheel[i]) break;
        }
    } while (i == *p1);
    *p2 = i;

    FREE(wheel);
    return 1;
}
