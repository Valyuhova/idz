from __future__ import annotations

import time
import heapq
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict


@dataclass
class Counters:
    comparisons: int = 0
    heap_push: int = 0
    heap_pop: int = 0
    relax_checks: int = 0
    dsu_find: int = 0
    dsu_union: int = 0
    edges_sorted: int = 0

    def total(self) -> int:
        return (
            self.comparisons
            + self.heap_push
            + self.heap_pop
            + self.relax_checks
            + self.dsu_find
            + self.dsu_union
            + self.edges_sorted
        )


class DSU:
    def __init__(self, n: int, c: Counters):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.c = c

    def find(self, x: int) -> int:
        self.c.dsu_find += 1
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
            self.c.dsu_find += 1
        return x

    def union(self, a: int, b: int) -> bool:
        self.c.dsu_union += 1
        ra, rb = self.find(a), self.find(b)
        self.c.comparisons += 1
        if ra == rb:
            return False

        self.c.comparisons += 1
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
        return True


class Graph:

    def __init__(self, n: int):
        self.n = n
        self.adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
        self._edges: List[Tuple[int, int, int]] = []

    def add_edge(self, u: int, v: int, w: int) -> None:
        if u == v:
            return
        self.adj[u].append((v, w))
        self.adj[v].append((u, w))
        a, b = (u, v) if u < v else (v, u)
        self._edges.append((w, a, b))

    def unique_edges(self) -> List[Tuple[int, int, int]]:
        seen = set()
        out = []
        for w, u, v in self._edges:
            key = (u, v, w)
            if key not in seen:
                seen.add(key)
                out.append((w, u, v))
        return out


def mst_kruskal(g: Graph) -> Tuple[List[Tuple[int, int, int]], int, Counters]:
    c = Counters()
    dsu = DSU(g.n, c)

    edges = g.unique_edges()
    c.edges_sorted += len(edges)
    edges.sort(key=lambda x: x[0])

    mst: List[Tuple[int, int, int]] = []
    total_w = 0

    for w, u, v in edges:
        ru = dsu.find(u)
        rv = dsu.find(v)
        c.comparisons += 1
        if ru != rv:
            dsu.union(ru, rv)
            mst.append((u, v, w))
            total_w += w
            if len(mst) == g.n - 1:
                break

    return mst, total_w, c


def mst_prim(g: Graph, start: int = 0) -> Tuple[List[Tuple[int, int, int]], int, Counters]:
    c = Counters()
    INF = 10**18

    key = [INF] * g.n
    parent: List[Optional[int]] = [None] * g.n
    in_mst = [False] * g.n

    key[start] = 0
    heap: List[Tuple[int, int]] = [(0, start)]
    c.heap_push += 1

    while heap:
        c.heap_pop += 1
        cur_key, u = heapq.heappop(heap)
        if in_mst[u]:
            continue
        in_mst[u] = True

        for v, w in g.adj[u]:
            c.relax_checks += 1
            c.comparisons += 1
            if (not in_mst[v]) and (w < key[v]):
                key[v] = w
                parent[v] = u
                heapq.heappush(heap, (key[v], v))
                c.heap_push += 1

    mst: List[Tuple[int, int, int]] = []
    total_w = 0
    for v in range(g.n):
        if v == start:
            continue
        if parent[v] is None:
            continue
        mst.append((parent[v], v, key[v]))
        total_w += key[v]

    return mst, total_w, c


def gen_connected_graph(n: int, m: int, w_min: int = 1, w_max: int = 20, seed: int = 1) -> Graph:
    if m < n - 1:
        raise ValueError("m має бути >= n-1 для зв’язного графа")

    rnd = random.Random(seed)
    g = Graph(n)

    verts = list(range(n))
    rnd.shuffle(verts)
    for i in range(1, n):
        u = verts[i]
        v = verts[rnd.randrange(0, i)]
        w = rnd.randint(w_min, w_max)
        g.add_edge(u, v, w)

    added = n - 1
    used = set((min(u, v), max(u, v)) for _, u, v in g.unique_edges())

    while added < m:
        u = rnd.randrange(n)
        v = rnd.randrange(n)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in used:
            continue
        used.add((a, b))
        w = rnd.randint(w_min, w_max)
        g.add_edge(u, v, w)
        added += 1

    return g


def run_once(g: Graph, start: int = 0) -> Dict[str, Dict]:
    t0 = time.perf_counter()
    p_edges, p_w, p_c = mst_prim(g, start=start)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    k_edges, k_w, k_c = mst_kruskal(g)
    t3 = time.perf_counter()

    return {
        "Prim": {"edges": p_edges, "weight": p_w, "time_ms": (t1 - t0) * 1000.0, "ops": p_c.total()},
        "Kruskal": {"edges": k_edges, "weight": k_w, "time_ms": (t3 - t2) * 1000.0, "ops": k_c.total()},
    }


def benchmark_avg(g: Graph, repeats: int = 25, start: int = 0) -> Dict[str, Dict]:
    prim_times = []
    krus_times = []
    prim_ops = krus_ops = 0
    prim_w = krus_w = None

    for _ in range(repeats):
        r = run_once(g, start=start)
        prim_times.append(r["Prim"]["time_ms"])
        krus_times.append(r["Kruskal"]["time_ms"])
        prim_ops = r["Prim"]["ops"]
        krus_ops = r["Kruskal"]["ops"]
        prim_w = r["Prim"]["weight"]
        krus_w = r["Kruskal"]["weight"]

    return {
        "Prim": {"weight": prim_w, "time_ms_avg": sum(prim_times) / len(prim_times), "ops": prim_ops},
        "Kruskal": {"weight": krus_w, "time_ms_avg": sum(krus_times) / len(krus_times), "ops": krus_ops},
    }


def print_header():
    print("=" * 78)
    print("ПОРІВНЯННЯ АЛГОРИТМІВ ПРИМА ТА КРУСКАЛА (MST)")
    print("Порівнюємо: час виконання та кількість операцій")
    print("=" * 78)


def print_variant_graph(edges_1based: List[Tuple[int, int, int]], n: int):
    print("\nДАНІ ГРАФА:")
    print(f"Вершини: 1..{n}")
    print("Ребра (u, v, w):")
    print(", ".join([f"({u},{v},{w})" for (u, v, w) in edges_1based]))


def print_single_result(name: str, result: Dict[str, Dict]):
    print(f"\nРЕЗУЛЬТАТ ДЛЯ ГРАФА: {name}")
    print("-" * 78)

    print("Алгоритм Прима:")
    print(f"  Вага мінімального остового дерева: {result['Prim']['weight']}")
    print(f"  Час виконання (мс): {result['Prim']['time_ms']:.3f}")
    print(f"  Кількість операцій: {result['Prim']['ops']}")

    print("\nАлгоритм Крускала:")
    print(f"  Вага мінімального остового дерева: {result['Kruskal']['weight']}")
    print(f"  Час виконання (мс): {result['Kruskal']['time_ms']:.3f}")
    print(f"  Кількість операцій: {result['Kruskal']['ops']}")

    faster = "Прима" if result["Prim"]["time_ms"] < result["Kruskal"]["time_ms"] else "Крускала"
    print(f"\nВисновок: для цього графа швидшим є алгоритм {faster}.")


def print_table_ua(rows: List[Dict]):
    print("\nПОРІВНЯЛЬНА ТАБЛИЦЯ (середній час за кілька запусків)")
    print("-" * 120)
    print("{:<12} {:>4} {:>6} {:>10} {:>10} {:>14} {:>16} {:>10} {:>10} {:>10}".format(
        "Тип графа", "n", "m", "Вага П", "Вага К", "Час Прима", "Час Крускала", "Оп. П", "Оп. К", "Швидший"
    ))
    print("-" * 120)

    for r in rows:
        faster = "Прима" if r["Prim_t"] < r["Kruskal_t"] else "Крускала"
        print("{:<12} {:>4} {:>6} {:>10} {:>10} {:>14.3f} {:>16.3f} {:>10} {:>10} {:>10}".format(
            r["name"], r["n"], r["m"],
            r["Prim_w"], r["Kruskal_w"],
            r["Prim_t"], r["Kruskal_t"],
            r["Prim_ops"], r["Kruskal_ops"],
            faster
        ))

    print("-" * 120)


def print_final_conclusion():
    print("\nЗАГАЛЬНИЙ ВИСНОВОК:")
    print("Крускал зазвичай вигідніший для розріджених графів (мало ребер).")
    print("Прим часто кращий для щільних графів (багато ребер).")
    print("Обидва алгоритми повинні давати однакову мінімальну вагу MST (якщо граф зв’язний).")


def main():
    print_header()

    n = 10
    edges_1based = [
        (1, 2, 5),
        (1, 3, 8),
        (2, 3, 10),
        (2, 4, 5),
        (2, 5, 7),
        (3, 4, 6),
        (3, 7, 2),
        (4, 5, 1),
        (4, 6, 4),
        (4, 7, 5),
        (5, 6, 9),
        (5, 8, 10),
        (8, 9, 8),
        (6, 9, 11),
        (9, 10, 7),
        (7, 10, 12),
    ]

    print_variant_graph(edges_1based, n)

    g_var = Graph(n)
    for u, v, w in edges_1based:
        g_var.add_edge(u - 1, v - 1, w)

    res_once = run_once(g_var, start=0)
    print_single_result("Варіант 1", res_once)

    tests = [
        ("Розріджений", gen_connected_graph(n=200, m=400, seed=1)),
        ("Середній",    gen_connected_graph(n=200, m=2000, seed=2)),
        ("Щільний",     gen_connected_graph(n=200, m=12000, seed=3)),
    ]

    rows = []
    for name, g in tests:
        r = benchmark_avg(g, repeats=25, start=0)
        rows.append({
            "name": name,
            "n": g.n,
            "m": len(g.unique_edges()),
            "Prim_w": r["Prim"]["weight"],
            "Kruskal_w": r["Kruskal"]["weight"],
            "Prim_t": r["Prim"]["time_ms_avg"],
            "Kruskal_t": r["Kruskal"]["time_ms_avg"],
            "Prim_ops": r["Prim"]["ops"],
            "Kruskal_ops": r["Kruskal"]["ops"],
        })

    print_table_ua(rows)
    print_final_conclusion()


if __name__ == "__main__":
    main()