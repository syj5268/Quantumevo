# CUDD Primitives Reference for `cuddFunc`

Primitives actually used by cuddSifting, cuddAnnealing, cuddSwapping, etc.
All are available via `#include "cuddInt.h"`.

---

## 1. `cuddSwapInPlace` — the only primitive that changes variable order

```c
int cuddSwapInPlace(DdManager *table, int x, int y);
// Precondition: y == x + 1
```

Swaps adjacent BDD levels `x` and `x+1` in-place.  
Returns the new **total live node count** (`table->keys - table->isolated`), or **0** on error.

After the call:
- `table->invperm[x]` and `table->invperm[y]` are exchanged
- `table->perm[...]` is updated accordingly
- `table->keys` is updated

**Valid call range inside `cuddFunc`:** `x` in `[lower, upper-1]`, `y = x+1`.

Every CUDD reordering algorithm (sifting, annealing, genetic, window, ...) is entirely built from this one function.

---

## 2. `Move` — recording swaps for backtracking

Defined in `cuddInt.h`:

```c
typedef struct Move {
    int x;          // lower level that was swapped
    int y;          // upper level (always x+1)
    int size;       // total live node count AFTER this swap
    struct Move *next;  // linked list (stack, LIFO)
} Move;
```

Used by all sifting algorithms to record the sequence of swaps, then walk backward to find and restore the best position.

### Allocate a Move node

```c
Move *m = (Move *)cuddDynamicAllocNode(table);
if (m == NULL) goto oom;   // OOM: cuddDynamicAllocNode returns NULL
m->x = x;
m->y = y;
m->size = size;
m->next = moves;
moves = m;
```

`cuddDynamicAllocNode` is declared in `cuddInt.h`:
```c
DdNode *cuddDynamicAllocNode(DdManager *table);
```
Returns a recycled node from CUDD's free list (cast to `Move *`). Returns NULL on OOM.

### Free a Move node

```c
cuddDeallocMove(table, m);   // macro defined in cuddInt.h
```

Always free every allocated Move before returning (both success and failure paths).

### Backtrack to best position (sifting pattern)

After sifting a variable up or down and recording all moves:

```c
// Walk backward through the move list; stop at the best (minimum) size.
// cuddSifting / ddSiftingBackward logic:
int size = initialSize;
while (moves != NULL) {
    if (moves->size < size)
        size = moves->size;
    // if current position is already optimal, stop undoing
    if (size == moves->size) break;
    cuddSwapInPlace(table, moves->x, moves->y);  // undo this swap
    Move *tmp = moves->next;
    cuddDeallocMove(table, moves);
    moves = tmp;
}
// Free remaining moves
while (moves != NULL) {
    Move *tmp = moves->next;
    cuddDeallocMove(table, moves);
    moves = tmp;
}
```

---

## 3. `cuddTestInteract` — skip non-interacting pairs

```c
int cuddTestInteract(DdManager *table, int x, int y);
// x, y are variable INDICES (from table->invperm), NOT levels.
```

Returns 1 if variables `x` and `y` interact (they appear together in some BDD path), 0 otherwise.  
Non-interacting variables can be swapped at zero cost (no node change). Used by `ddSiftingUp`/`ddSiftingDown` to compute a lower bound and prune early.

Example from `ddSiftingUp`:
```c
if (cuddTestInteract(table, xindex, yindex)) {
    isolated = table->vars[xindex]->ref == 1;
    L += (int)table->subtables[y].keys - isolated;
}
```

---

## 4. `Cudd_Random` — internal PRNG

```c
unsigned int Cudd_Random(DdManager *table);
```

Returns a pseudo-random unsigned integer in `[1, 2^31 - 2]`, seeded by `--reorder-seed`.

Common idioms (used in cuddSwapping, cuddAnnealing):
```c
// Random int in [lower, upper] (both inclusive):
int r = lower + (int)(Cudd_Random(table) % (unsigned)(upper - lower + 1));

// Random double in [0, 1):
double d = (double)Cudd_Random(table) / 2147483561.0;
```

---

## 5. `ALLOC` / `FREE` — memory macros

```c
int *arr = ALLOC(int, n);     // like malloc(n * sizeof(int))
if (arr == NULL) { table->errorCode = CUDD_MEMORY_OUT; return 0; }
FREE(arr);                    // like free(arr)
```

Never use `malloc`/`free` directly. `ALLOC` integrates with CUDD's OOM tracking.  
On allocation failure: set `table->errorCode = CUDD_MEMORY_OUT` and return 0.

---

## 6. `Cudd_SharingSize` — shared-node metric

```c
int Cudd_SharingSize(DdNode **roots, int n);
```

Counts shared BDD nodes reachable from `roots[0..n-1]`.  
More accurate than `table->keys - table->isolated` when only circuit outputs matter.

In `cuddFunc.c`, the output context is:
```c
static DdNode **g_func_outputs;   // set externally via Cudd_SetFuncOutputs
static int      g_func_n_outputs;

// Use:
int size = (g_func_outputs && g_func_n_outputs > 0)
         ? Cudd_SharingSize(g_func_outputs, g_func_n_outputs)
         : (int)(table->keys - table->isolated);
```

---

## 7. Key `DdManager` Fields

```c
table->size                    // int: total number of BDD variables
table->invperm[level]          // int: variable INDEX at BDD level
table->perm[var_index]         // int: BDD level of variable with this index
table->keys                    // unsigned int: total live nodes (BDD+ADD)
table->isolated                // unsigned int: isolated (unreferenced) nodes
table->subtables[level].keys   // unsigned int: live nodes at this BDD level
table->errorCode               // set to CUDD_MEMORY_OUT on allocation failure
table->maxGrowth               // double: max allowed size growth factor (~1.2)
                               // used in sifting to prune search early
```

**Node count metric:** `table->keys - table->isolated`

**Snapshot current ordering (cuddAnnealing `copyOrder` pattern):**
```c
// Save: variable index at each relative position
for (int i = 0; i < n; i++)
    order[i] = table->invperm[lower + i];
```

**Per-level node count (used in cuddSifting for priority ordering):**
```c
// Sort variables by descending subtable size before sifting:
for (int i = 0; i < n; i++)
    keys[i] = table->subtables[lower + i].keys;
```

---

## 8. Error Handling Pattern

```c
int cuddFunc(DdManager *table, int lower, int upper) {
    int *buf = ALLOC(int, n);
    if (buf == NULL) { table->errorCode = CUDD_MEMORY_OUT; return 0; }

    // ... swap and check:
    int size = cuddSwapInPlace(table, x, x+1);
    if (size == 0) goto failure;     // 0 = OOM inside cuddSwapInPlace

    FREE(buf);
    return 1;

failure:
    FREE(buf);
    return 0;
}
```

`cuddSwapInPlace` returns 0 only on OOM (it sets `table->errorCode` internally).  
Always check its return value and `goto failure` on 0.
