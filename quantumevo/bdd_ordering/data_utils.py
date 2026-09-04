"""
BDD Ordering Instance Generation and BLIF Parsing

Uses blifparser library (same as BDD2Seq2/src/blif2graph/blif2graph.py)
to parse BLIF files and extract structural features.
"""

import os
import glob
from typing import Dict, List, Tuple, Any
import networkx as nx
import blifparser.blifparser as blifparser


def get_dataset_subdir() -> str:
    """
    Get the dataset subdirectory from environment or config.

    Priority:
        1. BDD_DATASET environment variable (set by eval.py)
        2. bdd_dataset in bdd_ordering.yaml config
        3. Default: 'use4train'

    Returns:
        Dataset subdirectory name (e.g. 'use4train')
    """
    # Check environment variable first (highest priority)
    env_dataset = os.environ.get('BDD_DATASET')
    if env_dataset:
        return env_dataset

    # Load from config file
    problem_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(problem_dir, '..', 'cfg', 'problem', 'bdd_ordering.yaml')

    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path) as f:
                yaml_config = yaml.safe_load(f) or {}
            return yaml_config.get('bdd_dataset', 'use4train')
        except Exception:
            pass

    return 'use4train'


def parse_blif(filepath: str) -> Dict[str, Any]:
    """
    Parse a BLIF file using blifparser library.

    Based on BDD2Seq2/src/blif2graph/blif2graph.py

    Args:
        filepath: Path to the BLIF file

    Returns:
        Dict with keys:
        - 'inputs': List[str] - input variable names
        - 'gates': List[Dict] - gate info (inputs, output, truth_table)
        - 'outputs': List[str] - output variable names
        - 'edges': List[Tuple[str, str]] - directed edges (src, dst)
        - 'filepath': str - original file path
        - 'circuit_name': str - circuit name from filename
    """
    # Parse using blifparser
    parser = blifparser.BlifParser(filepath)
    blif = parser.blif

    circuit_name = os.path.splitext(os.path.basename(filepath))[0]

    # Check if parsing was successful
    if blif is None:
        raise ValueError(f"Failed to parse {filepath}")

    if blif.inputs is None or blif.outputs is None:
        raise ValueError(f"Circuit {circuit_name} missing inputs/outputs")

    # Access input and output names
    inputs_list = blif.inputs.inputs if hasattr(blif.inputs, 'inputs') else []
    outputs_list = blif.outputs.outputs if hasattr(blif.outputs, 'outputs') else []

    if not inputs_list or len(inputs_list) == 0:
        raise ValueError(f"Circuit {circuit_name} has no inputs")

    # Extract gates from boolean functions
    gates = []
    for boolfunc in blif.booleanfunctions:
        gate = {
            'inputs': list(boolfunc.inputs),
            'output': boolfunc.output,
            'truth_table': list(boolfunc.truthtable) if boolfunc.truthtable else []
        }
        gates.append(gate)

    # Build edge list from gate connections
    edges = []
    for gate in gates:
        for inp in gate['inputs']:
            edges.append((inp, gate['output']))

    return {
        'inputs': inputs_list,
        'outputs': outputs_list,
        'gates': gates,
        'edges': edges,
        'filepath': filepath,
        'circuit_name': circuit_name
    }


def compute_node_features(blif_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Compute structural features for each node using NetworkX.

    Based on BDD2Seq2/src/blif2graph/blif2graph.py

    Args:
        blif_data: Parsed BLIF data from parse_blif()

    Returns:
        Dict mapping node_name -> {
            'type': int,              # 0=input, 1=gate, 2=output
            'topo_order': int,        # topological position
            'depth': int,             # depth from inputs
            'fan_in': int,            # number of incoming edges
            'fan_out': int,           # number of outgoing edges
            'output_influence': int,  # number of outputs this node affects
            'support_cone_size': int, # number of inputs this node depends on
            'gate_downstream': int,   # number of gates in downstream cone
            'avg_distance_to_output': float,  # average distance to outputs
            'reconvergence': int,     # number of reconvergent paths
        }
    """
    inputs = blif_data['inputs']
    outputs = blif_data['outputs']
    gates = blif_data['gates']
    edges = blif_data['edges']

    # Build NetworkX graph
    G = nx.DiGraph()

    # Add input nodes
    for inp in inputs:
        G.add_node(inp, type=0)

    # Add gate nodes and edges
    for gate in gates:
        G.add_node(gate['output'], type=1)
        for inp in gate['inputs']:
            if inp not in G:
                G.add_node(inp, type=1)  # intermediate node
            G.add_edge(inp, gate['output'])

    # Mark output nodes (some may already exist as gates)
    output_set = set(outputs)

    # Fan-in and Fan-out
    fan_in = dict(G.in_degree())
    fan_out = dict(G.out_degree())

    # Topological ordering
    try:
        topo_order_list = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        # Graph has cycles, use node order as fallback
        topo_order_list = list(G.nodes())

    topo_order = {node: idx for idx, node in enumerate(topo_order_list)}

    # Compute depth (longest path from any input)
    input_set = set(inputs)
    depth = {}

    for node in input_set:
        depth[node] = 0

    for node in topo_order_list:
        if node in input_set:
            continue
        max_pred_depth = -1
        for pred in G.predecessors(node):
            if pred in depth:
                max_pred_depth = max(max_pred_depth, depth[pred])
        depth[node] = max_pred_depth + 1 if max_pred_depth >= 0 else 0

    # Compute output_influence: how many outputs this node can reach
    output_influence = {}
    for node in G.nodes():
        reachable_outputs = set()
        # BFS from this node to find all reachable outputs
        visited = {node}
        queue = [node]
        while queue:
            curr = queue.pop(0)
            if curr in output_set:
                reachable_outputs.add(curr)
            for succ in G.successors(curr):
                if succ not in visited:
                    visited.add(succ)
                    queue.append(succ)
        output_influence[node] = len(reachable_outputs)

    # Compute support_cone_size: how many inputs this node depends on
    support_cone_size = {}
    for node in G.nodes():
        reachable_inputs = set()
        # Reverse BFS from this node to find all reachable inputs
        visited = {node}
        queue = [node]
        while queue:
            curr = queue.pop(0)
            if curr in input_set:
                reachable_inputs.add(curr)
            for pred in G.predecessors(curr):
                if pred not in visited:
                    visited.add(pred)
                    queue.append(pred)
        support_cone_size[node] = len(reachable_inputs)

    # Compute gate_downstream: number of gates in downstream cone
    gate_downstream = {}
    for node in G.nodes():
        downstream_gates = set()
        visited = {node}
        queue = [node]
        while queue:
            curr = queue.pop(0)
            node_type_curr = G.nodes[curr].get('type', 1)
            if curr != node and node_type_curr == 1:
                downstream_gates.add(curr)
            for succ in G.successors(curr):
                if succ not in visited:
                    visited.add(succ)
                    queue.append(succ)
        gate_downstream[node] = len(downstream_gates)

    # Compute avg_distance_to_output: average shortest path to all reachable outputs
    avg_distance_to_output = {}
    for node in G.nodes():
        distances = []
        for output in output_set:
            try:
                if nx.has_path(G, node, output):
                    dist = nx.shortest_path_length(G, node, output)
                    distances.append(dist)
            except (nx.NodeNotFound, nx.NetworkXError):
                pass
        avg_distance_to_output[node] = sum(distances) / len(distances) if distances else 0.0

    # Compute reconvergence: count paths that reconverge
    reconvergence = {}
    for node in G.nodes():
        reconverge_count = 0
        # For each successor, count how many of its descendants can be reached by multiple paths from node
        successors = list(G.successors(node))
        if len(successors) > 1:
            # Find all descendants reachable from node
            descendants = set()
            visited = {node}
            queue = [node]
            while queue:
                curr = queue.pop(0)
                for succ in G.successors(curr):
                    descendants.add(succ)
                    if succ not in visited:
                        visited.add(succ)
                        queue.append(succ)
            
            # For each descendant, check if reachable from multiple successors
            for desc in descendants:
                reachable_from = sum(1 for succ in successors if nx.has_path(G, succ, desc))
                if reachable_from > 1:
                    reconverge_count += 1
        reconvergence[node] = reconverge_count

    # Build features dict
    features = {}
    for node in G.nodes():
        node_type = G.nodes[node].get('type', 1)
        if node in input_set:
            node_type = 0
        elif node in output_set and node_type != 0:
            node_type = 2 if fan_out.get(node, 0) == 0 else 1

        features[node] = {
            'type': node_type,
            'topo_order': topo_order.get(node, 0),
            'depth': depth.get(node, 0),
            'fan_in': fan_in.get(node, 0),
            'fan_out': fan_out.get(node, 0),
            'output_influence': output_influence.get(node, 0),
            'support_cone_size': support_cone_size.get(node, 0),
            'gate_downstream': gate_downstream.get(node, 0),
            'avg_distance_to_output': avg_distance_to_output.get(node, 0.0),
            'reconvergence': reconvergence.get(node, 0),
        }

    return features


def get_best_bdd_size(blif_path: str) -> int:
    """
    Get the smallest BDD size from best_algorithm.txt.

    Note: This value represents shared BDD nodes (Cudd_SharingSize),
    which counts unique nodes across all outputs.

    Returns:
        Smallest BDD size (shared nodes), or -1 if not found
    """
    blif_dir = os.path.dirname(blif_path)
    blif_name = os.path.splitext(os.path.basename(blif_path))[0]

    best_algo_file = os.path.join(blif_dir, f"{blif_name}_BDD_all", "best_algorithm.txt")

    if os.path.exists(best_algo_file):
        try:
            with open(best_algo_file, 'r') as f:
                for line in f:
                    if line.startswith("Smallest BDD size:"):
                        return int(line.split(":")[1].strip())
        except Exception:
            pass

    return -1


def get_best_quantum_cost(blif_path: str) -> int:
    """
    Get the smallest quantum cost from best_algorithm.txt.

    Used for quantum cost based evaluation.

    Returns:
        Smallest quantum cost, or -1 if not found
    """
    blif_dir = os.path.dirname(blif_path)
    blif_name = os.path.splitext(os.path.basename(blif_path))[0]

    best_algo_file = os.path.join(blif_dir, f"{blif_name}_BDD_all", "best_algorithm.txt")

    if os.path.exists(best_algo_file):
        try:
            with open(best_algo_file, 'r') as f:
                for line in f:
                    if line.startswith("Smallest quantum cost:"):
                        return int(line.split(":")[1].strip())
        except Exception:
            pass

    return -1


def get_best_metric(blif_path: str, metric: str = 'bdd_nodes') -> int:
    """
    Get the best metric value from best_algorithm.txt.

    Args:
        blif_path: Path to BLIF file
        metric: 'bdd_nodes' or 'quantum_cost'

    Returns:
        Best metric value, or -1 if not found
    """
    if metric == 'quantum_cost':
        return get_best_quantum_cost(blif_path)
    else:
        return get_best_bdd_size(blif_path)


def is_valid_instance(blif_path: str) -> bool:
    """
    Check if the instance is valid by looking at best_algorithm.txt.

    Skip instances where:
    - best_algorithm.txt contains "No valid algorithms found"
    - Smallest BDD size <= 2 (too trivial)

    Directory structure:
    - BLIF: all_dataset/{name}.blif
    - best_algorithm.txt: all_dataset/{name}_BDD_all/best_algorithm.txt
    """
    blif_dir = os.path.dirname(blif_path)
    blif_name = os.path.splitext(os.path.basename(blif_path))[0]

    # Look for best_algorithm.txt in {name}_BDD_all/ subdirectory
    best_algo_file = os.path.join(blif_dir, f"{blif_name}_BDD_all", "best_algorithm.txt")

    if os.path.exists(best_algo_file):
        try:
            with open(best_algo_file, 'r') as f:
                content = f.read()
                
                # Skip if no valid algorithms found
                if "No valid algorithms found" in content:
                    return False
                
                # Skip if BDD size is too small (trivial cases)
                for line in content.split('\n'):
                    if line.startswith("Smallest BDD size:") or line.startswith("Smallest DAG size:"):
                        bdd_size = int(line.split(":")[1].strip())
                        if bdd_size <= 2:
                            return False
                        break
        except Exception:
            pass

    return True


def load_training_instances(dataset_dir: str, max_gates: int = 1500) -> List[str]:
    """
    Load list of BLIF file paths for training with size filtering.

    Args:
        dataset_dir: Directory containing BLIF files
        max_gates: Maximum number of gates allowed (default 1500)

    Returns:
        List of absolute paths to valid BLIF files
    """
    patterns = [
        os.path.join(dataset_dir, "*.blif"),
        os.path.join(dataset_dir, "**", "*.blif"),
    ]

    blif_files = []
    for pattern in patterns:
        blif_files.extend(glob.glob(pattern, recursive=True))

    # Remove duplicates and sort
    blif_files = sorted(list(set(blif_files)))

    # Filter out invalid instances (best_algorithm.txt says "No valid algorithms found")
    valid_files = [f for f in blif_files if is_valid_instance(f)]
    
    # Filter by circuit size to avoid very large or very small circuits
    # Also filter out problematic circuit families
    blacklist_prefixes = ['C3540', 'c3540', 'C5315', 'c5315', 'C7552', 'c7552', 'large_circuit']
    
    filtered_files = []
    filtered_out = []  # Track what was filtered out
    for blif_path in valid_files:
        try:
            circuit_name = os.path.basename(blif_path)
            
            # Skip blacklisted circuit families
            if any(circuit_name.startswith(prefix) for prefix in blacklist_prefixes):
                filtered_out.append((circuit_name, -1, -1))
                continue
            
            blif_data = parse_blif(blif_path)
            num_inputs = len(blif_data['inputs'])
            num_gates = len(blif_data['gates'])
            
            # Skip very small circuits (inputs < 2) or very large circuits (gates > max_gates)
            if num_inputs >= 2 and num_gates <= max_gates:
                filtered_files.append(blif_path)
            else:
                filtered_out.append((circuit_name, num_inputs, num_gates))
        except:
            # Skip files that can't be parsed
            continue
    
    print(f"[*] Size filtering: {len(filtered_files)}/{len(valid_files)} instances (inputs≥2, gates≤{max_gates}, blacklist={blacklist_prefixes})")
    
    # Show statistics of filtered out circuits
    if filtered_out:
        gate_counts = [g for _, _, g in filtered_out]
        print(f"[*] Filtered out {len(filtered_out)} circuits:")
        print(f"    Gates: min={min(gate_counts)}, max={max(gate_counts)}, avg={int(sum(gate_counts)/len(gate_counts))}")
        # Show some examples
        large_circuits = sorted(filtered_out, key=lambda x: x[2], reverse=True)[:5]
        print(f"    Largest circuits:")
        for name, inputs, gates in large_circuits:
            print(f"      {name}: {inputs} inputs, {gates} gates")
    
    return filtered_files


def sample_train_val_instances(train_size: int, val_size: int, dataset_dir: str, max_gates: int = 1500):
    """
    Sample both train and val instances at once, ensuring no circuit type overlap.
    
    Args:
        train_size: Number of training instances
        val_size: Number of validation instances
        dataset_dir: Path to dataset directory
        max_gates: Maximum number of gates for filtering
    
    Returns:
        Tuple of (train_instances, val_instances)
    """
    import numpy as np
    
    # Check cache
    train_cache = os.path.join(dataset_dir, f"train_{train_size}.txt")
    val_cache = os.path.join(dataset_dir, f"val_{val_size}.txt")
    
    dataset_subdir = get_dataset_subdir()

    if os.path.exists(train_cache) and os.path.exists(val_cache):
        print(f"[*] Loading from cache: {train_cache} and {val_cache}")
        train_dir = os.path.join(dataset_dir, dataset_subdir, "all_dataset")

        with open(train_cache, 'r') as f:
            train_names = [line.strip() for line in f if line.strip()]
        with open(val_cache, 'r') as f:
            val_names = [line.strip() for line in f if line.strip()]

        train_instances = [os.path.join(train_dir, name) for name in train_names]
        val_instances = [os.path.join(train_dir, name) for name in val_names]

        print(f"[*] Loaded {len(train_instances)} train + {len(val_instances)} val instances (from {dataset_subdir})")
        return train_instances, val_instances

    # Load and group by circuit type
    print(f"[*] Sampling {train_size} train + {val_size} val instances...")
    train_dir = os.path.join(dataset_dir, dataset_subdir, "all_dataset")
    all_instances = load_training_instances(train_dir, max_gates=max_gates)
    
    circuit_types = {}
    for blif_path in all_instances:
        circuit_name = os.path.basename(blif_path)
        prefix = circuit_name.split('_')[0]
        if prefix not in circuit_types:
            circuit_types[prefix] = []
        circuit_types[prefix].append(blif_path)
    
    print(f"[*] Found {len(circuit_types)} circuit types")
    
    # Split circuit types for train and val
    np.random.seed(42)
    all_types = list(circuit_types.keys())
    np.random.shuffle(all_types)
    
    # Allocate circuit types: 70% for train, 30% for val
    split_idx = int(len(all_types) * 0.7)
    train_types = all_types[:split_idx]
    val_types = all_types[split_idx:]
    
    print(f"[*] Split: {len(train_types)} types for train, {len(val_types)} types for val")
    
    # Sample train instances
    np.random.seed(0)
    train_instances = []
    train_selected = {}
    
    for chosen_type in train_types:
        if len(train_instances) >= train_size:
            break
        if circuit_types[chosen_type]:
            chosen_instance = np.random.choice(circuit_types[chosen_type])
            train_instances.append(chosen_instance)
            try:
                blif_data = parse_blif(chosen_instance)
                num_gates = len(blif_data['gates'])
                if chosen_type not in train_selected:
                    train_selected[chosen_type] = []
                train_selected[chosen_type].append(num_gates)
            except:
                if chosen_type not in train_selected:
                    train_selected[chosen_type] = []
                train_selected[chosen_type].append(-1)
            circuit_types[chosen_type].remove(chosen_instance)
    
    # Fill remaining train instances
    while len(train_instances) < train_size:
        available = [t for t in train_types if circuit_types[t]]
        if not available:
            break
        chosen_type = np.random.choice(available)
        chosen_instance = np.random.choice(circuit_types[chosen_type])
        train_instances.append(chosen_instance)
        try:
            blif_data = parse_blif(chosen_instance)
            train_selected[chosen_type].append(len(blif_data['gates']))
        except:
            train_selected[chosen_type].append(-1)
        circuit_types[chosen_type].remove(chosen_instance)
    
    # Sample val instances (from different circuit types)
    np.random.seed(2)
    val_instances = []
    val_selected = {}
    
    for chosen_type in val_types:
        if len(val_instances) >= val_size:
            break
        if circuit_types[chosen_type]:
            chosen_instance = np.random.choice(circuit_types[chosen_type])
            val_instances.append(chosen_instance)
            try:
                blif_data = parse_blif(chosen_instance)
                num_gates = len(blif_data['gates'])
                if chosen_type not in val_selected:
                    val_selected[chosen_type] = []
                val_selected[chosen_type].append(num_gates)
            except:
                if chosen_type not in val_selected:
                    val_selected[chosen_type] = []
                val_selected[chosen_type].append(-1)
            circuit_types[chosen_type].remove(chosen_instance)
    
    # Fill remaining val instances
    while len(val_instances) < val_size:
        available = [t for t in val_types if circuit_types[t]]
        if not available:
            break
        chosen_type = np.random.choice(available)
        chosen_instance = np.random.choice(circuit_types[chosen_type])
        val_instances.append(chosen_instance)
        try:
            blif_data = parse_blif(chosen_instance)
            val_selected[chosen_type].append(len(blif_data['gates']))
        except:
            val_selected[chosen_type].append(-1)
        circuit_types[chosen_type].remove(chosen_instance)
    
    # Print diversity
    print(f"\n[*] Train diversity ({len(train_selected)} types):")
    train_info = [(t, len(g), int(np.mean([x for x in g if x > 0])) if any(x > 0 for x in g) else 0,
                   min([x for x in g if x > 0]) if any(x > 0 for x in g) else 0,
                   max([x for x in g if x > 0]) if any(x > 0 for x in g) else 0)
                  for t, g in train_selected.items()]
    train_info.sort(key=lambda x: x[1], reverse=True)
    for info in train_info[:10]:
        print(f"    {info[0]}: {info[1]} circuits, gates={info[2]} (range: {info[3]}-{info[4]})")
    
    print(f"\n[*] Val diversity ({len(val_selected)} types):")
    val_info = [(t, len(g), int(np.mean([x for x in g if x > 0])) if any(x > 0 for x in g) else 0,
                 min([x for x in g if x > 0]) if any(x > 0 for x in g) else 0,
                 max([x for x in g if x > 0]) if any(x > 0 for x in g) else 0)
                for t, g in val_selected.items()]
    val_info.sort(key=lambda x: x[1], reverse=True)
    for info in val_info[:10]:
        print(f"    {info[0]}: {info[1]} circuits, gates={info[2]} (range: {info[3]}-{info[4]})")
    
    # Save to cache
    print(f"\n[*] Saving to cache...")
    with open(train_cache, 'w') as f:
        for inst in train_instances:
            f.write(f"{os.path.basename(inst)}\n")
    with open(val_cache, 'w') as f:
        for inst in val_instances:
            f.write(f"{os.path.basename(inst)}\n")
    
    print(f"[*] Saved: {train_cache}, {val_cache}")
    return train_instances, val_instances


def sample_instances(problem_size: int, mode: str, dataset_dir: str, max_gates: int = 1500) -> List[str]:
    """
    Sample instances with diversity and caching.
    
    Args:
        problem_size: Number of instances to sample
        mode: 'train' or 'val'
        dataset_dir: Path to dataset directory
        max_gates: Maximum number of gates for filtering
    
    Returns:
        List of selected instance paths
    """
    import numpy as np

    # Get dataset subdirectory from config
    dataset_subdir = get_dataset_subdir()

    # use4train keeps train/val caches inside the use4train subdirectory
    if dataset_subdir == "use4train":
        if mode == "val":
            cache_file = os.path.join(dataset_dir, "use4train", f"val_pla_{problem_size}.txt")
        else:
            cache_file = os.path.join(dataset_dir, "use4train", f"train_pla_{problem_size}.txt")
    else:
        cache_file = os.path.join(dataset_dir, f"{mode}_{problem_size}.txt")

    # Try to load from cache first
    if os.path.exists(cache_file):
        print(f"[✓] Cache file exists: {os.path.basename(cache_file)}")
        print(f"[*] Loading instances from cache: {cache_file}")
        train_dir = os.path.join(dataset_dir, dataset_subdir, "all_dataset")
        with open(cache_file, 'r') as f:
            circuit_names = [line.strip() for line in f if line.strip()]
        # Convert circuit names to full paths
        instances = [os.path.join(train_dir, name) for name in circuit_names]
        print(f"[*] Loaded {len(instances)} instances from cache (from {dataset_subdir})")
        return instances

    # Cache miss: sample and save
    print(f"[!] Cache file not found: {os.path.basename(cache_file)}")
    print(f"[*] Sampling instances and generating cache...")
    train_dir = os.path.join(dataset_dir, dataset_subdir, "all_dataset")
    
    # Load with size filtering
    all_instances = load_training_instances(train_dir, max_gates=max_gates)
    
    # Group by circuit type for diversity
    circuit_types = {}
    for blif_path in all_instances:
        circuit_name = os.path.basename(blif_path)
        prefix = circuit_name.split('_')[0]  # e.g., 'apex6' from 'apex6_n10_m15.blif'
        if prefix not in circuit_types:
            circuit_types[prefix] = []
        circuit_types[prefix].append(blif_path)
    
    print(f"[*] Found {len(circuit_types)} circuit types")
    
    # Set random seed based on mode
    seed = 0 if mode == 'train' else 2
    np.random.seed(seed)
    
    instances = []
    selected_types = {}  # Track circuit type -> list of gate counts
    
    # Phase 1: Pick at least one from each circuit type (up to problem_size)
    circuit_type_list = list(circuit_types.keys())
    np.random.shuffle(circuit_type_list)  # Randomize order
    
    for chosen_type in circuit_type_list:
        if len(instances) >= problem_size:
            break
        if circuit_types[chosen_type]:
            chosen_instance = np.random.choice(circuit_types[chosen_type])
            instances.append(chosen_instance)
            # Store gate count for diversity tracking
            try:
                blif_data = parse_blif(chosen_instance)
                num_gates = len(blif_data['gates'])
                if chosen_type not in selected_types:
                    selected_types[chosen_type] = []
                selected_types[chosen_type].append(num_gates)
            except:
                if chosen_type not in selected_types:
                    selected_types[chosen_type] = []
                selected_types[chosen_type].append(-1)
            circuit_types[chosen_type].remove(chosen_instance)
    
    # Phase 2: Fill remaining with round-robin from all types
    while len(instances) < problem_size:
        available_types = [t for t in circuit_type_list if circuit_types[t]]
        if not available_types:
            break
        
        chosen_type = np.random.choice(available_types)
        chosen_instance = np.random.choice(circuit_types[chosen_type])
        instances.append(chosen_instance)
        # Store gate count
        try:
            blif_data = parse_blif(chosen_instance)
            num_gates = len(blif_data['gates'])
            selected_types[chosen_type].append(num_gates)
        except:
            selected_types[chosen_type].append(-1)
        circuit_types[chosen_type].remove(chosen_instance)
    
    # Print diversity summary with gate counts
    print(f"[*] Sampled from {len(selected_types)}/{len(circuit_type_list)} circuit types")
    diversity_info = [(type_name, len(gates), int(np.mean([g for g in gates if g > 0])) if any(g > 0 for g in gates) else 0,
                      min([g for g in gates if g > 0]) if any(g > 0 for g in gates) else 0,
                      max([g for g in gates if g > 0]) if any(g > 0 for g in gates) else 0)
                     for type_name, gates in selected_types.items()]
    diversity_info.sort(key=lambda x: x[1], reverse=True)
    print(f"[*] {mode.capitalize()} diversity (type, count, avg_gates, min_gates, max_gates):")
    for info in diversity_info[:10]:
        print(f"    {info[0]}: {info[1]} circuits, gates={info[2]} (range: {info[3]}-{info[4]})")
    
    # Save to cache (only circuit names, not full paths)
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    print(f"[*] Saving instances to cache: {cache_file}")
    with open(cache_file, 'w') as f:
        for inst in instances:
            circuit_name = os.path.basename(inst)
            f.write(f"{circuit_name}\n")
    print(f"[✓] Cache file generated: {os.path.basename(cache_file)} ({len(instances)} instances)")
    
    return instances


def load_validation_instances(dataset_dir: str) -> List[str]:
    """
    Load list of BLIF file paths for validation.

    Args:
        dataset_dir: Directory containing BLIF files (e.g., use4eval/)

    Returns:
        List of absolute paths to BLIF files
    """
    patterns = [
        os.path.join(dataset_dir, "**", "*.blif"),
    ]

    blif_files = []
    for pattern in patterns:
        blif_files.extend(glob.glob(pattern, recursive=True))

    blif_files = sorted(list(set(blif_files)))
    return blif_files



if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate instance samples for BDD ordering')
    parser.add_argument('train_size', type=int, help='Number of training instances')
    parser.add_argument('val_size', type=int, help='Number of validation instances')
    parser.add_argument('--max-gates', type=int, default=1500, help='Maximum number of gates (default: 1500)')
    
    args = parser.parse_args()
    
    # Get dataset directory
    basepath = os.path.dirname(__file__)
    dataset_dir = os.path.join(basepath, "dataset")
    
    # Sample instances (train and val with no circuit type overlap)
    print(f"[*] Sampling {args.train_size} train + {args.val_size} val instances")
    print(f"[*] Size limits: inputs≥2, gates≤{args.max_gates}")
    
    train_instances, val_instances = sample_train_val_instances(
        train_size=args.train_size,
        val_size=args.val_size,
        dataset_dir=dataset_dir,
        max_gates=args.max_gates
    )
    
    print(f"\n[*] Successfully sampled {len(train_instances)} train + {len(val_instances)} val instances")
    print(f"[*] Cache saved to: train_{args.train_size}.txt, val_{args.val_size}.txt")
