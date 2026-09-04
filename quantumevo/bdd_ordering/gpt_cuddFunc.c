#include "util.h"
#include "cuddInt.h"

static DdNode **g_func_outputs   = NULL;
static int      g_func_n_outputs = 0;

void Cudd_SetFuncOutputs(DdManager *dd, DdNode **nodes, int n)
{ (void)dd; g_func_outputs = nodes; g_func_n_outputs = n; }

void Cudd_ClearFuncOutputs(DdManager *dd)
{ (void)dd; g_func_outputs = NULL; g_func_n_outputs = 0; }

static int cmpDesc(const void *a, const void *b)
{
    const IndexKey *x = (const IndexKey *)a;
    const IndexKey *y = (const IndexKey *)b;
    return y->keys - x->keys;
}

static void freeMoves(DdManager *table, Move *moves)
{
    Move *next;
    while (moves != NULL && moves != (Move *)CUDD_OUT_OF_MEM) {
        next = moves->next;
        cuddDeallocMove(table, moves);
        moves = next;
    }
}

/* Open-coded ddSiftingAux: explore both directions and rollback to best size. */
static int siftOne(DdManager *table, int x, int xLow, int xHigh)
{
    Move *moveUp = NULL;
    Move *moveDown = NULL;
    int initialSize = (int)(table->keys - table->isolated);
    int result;

    if (x == xLow) {
        moveDown = ddSiftingDown(table, x, xHigh);
        if (moveDown == (Move *)CUDD_OUT_OF_MEM) goto fail;
        result = ddSiftingBackward(table, initialSize, moveDown);
        if (!result) goto fail;
    } else if (x == xHigh) {
        moveUp = ddSiftingUp(table, x, xLow);
        if (moveUp == (Move *)CUDD_OUT_OF_MEM) goto fail;
        result = ddSiftingBackward(table, initialSize, moveUp);
        if (!result) goto fail;
    } else if ((x - xLow) > (xHigh - x)) {
        moveDown = ddSiftingDown(table, x, xHigh);
        if (moveDown == (Move *)CUDD_OUT_OF_MEM) goto fail;
        if (moveDown != NULL) {
            x = moveDown->y;
        }
        moveUp = ddSiftingUp(table, x, xLow);
        if (moveUp == (Move *)CUDD_OUT_OF_MEM) goto fail;
        result = ddSiftingBackward(table, initialSize, moveUp);
        if (!result) goto fail;
    } else {
        moveUp = ddSiftingUp(table, x, xLow);
        if (moveUp == (Move *)CUDD_OUT_OF_MEM) goto fail;
        if (moveUp != NULL) {
            x = moveUp->x;
        }
        moveDown = ddSiftingDown(table, x, xHigh);
        if (moveDown == (Move *)CUDD_OUT_OF_MEM) goto fail;
        result = ddSiftingBackward(table, initialSize, moveDown);
        if (!result) goto fail;
    }

    freeMoves(table, moveDown);
    freeMoves(table, moveUp);
    return 1;

fail:
    freeMoves(table, moveDown);
    freeMoves(table, moveUp);
    return 0;
}

int
cuddFunc(
  DdManager *table,
  int lower,
  int upper)
{
    int i;
    int x;
    int size;
    IndexKey *vars;

    if (lower >= upper) return 1;

    size = table->size;
    vars = ALLOC(IndexKey, size);
    if (vars == NULL) {
        table->errorCode = CUDD_MEMORY_OUT;
        return 0;
    }

    for (i = 0; i < size; ++i) {
        x = table->perm[i];
        vars[i].index = i;
        vars[i].keys = (int)table->subtables[x].keys;
    }
    util_qsort(vars, size, sizeof(IndexKey), cmpDesc);

    for (i = 0; i < ddMin(table->siftMaxVar, size); ++i) {
        if (table->ddTotalNumberSwapping >= table->siftMaxSwap) break;
        if (util_cpu_time() - table->startTime + table->reordTime > table->timeLimit) {
            table->autoDyn = 0;
            break;
        }
        if (table->terminationCallback != NULL &&
            table->terminationCallback(table->tcbArg)) {
            table->autoDyn = 0;
            break;
        }

        x = table->perm[vars[i].index];
        if (x < lower || x > upper || table->subtables[x].bindVar == 1) {
            continue;
        }
        if (!siftOne(table, x, lower, upper)) {
            FREE(vars);
            return 0;
        }
    }

    FREE(vars);
    return 1;
}
