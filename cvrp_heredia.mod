# ============================================================
# cvrp_heredia.mod – Capacitated Vehicle Routing Problem
# Florida Bebidas – Provincia de Heredia
# ============================================================

set NODES;
set ARCS within {NODES, NODES};

param dist {ARCS} >= 0;
param demand {NODES} >= 0;
param capacity := 24;
param total_demand := sum {i in NODES} demand[i];

var y {ARCS} integer >= 0;
var f {ARCS} >= 0;

minimize TotalDist:
    sum {(i,j) in ARCS} dist[i,j] * y[i,j];

subject to TruckBalance {k in NODES}:
    sum {(i,k) in ARCS} y[i,k] - sum {(k,j) in ARCS} y[k,j] = 0;

subject to LoadBalance {k in NODES diff {0}}:
    sum {(i,k) in ARCS} f[i,k] - sum {(k,j) in ARCS} f[k,j] = demand[k];

subject to DepotOut:
    sum {(0,j) in ARCS} f[0,j] = total_demand;

subject to Capacity {(i,j) in ARCS}:
    f[i,j] <= capacity * y[i,j];
