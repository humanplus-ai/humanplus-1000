#define run original_check
#include <support/hand_ik_v3/src/collision.cpp>
#undef run

struct Regions : Tree {
    bool intersects(const V* points, const Box* bounds, int first, int second) const {
        if (!overlaps(bounds[first], bounds[second])) return false;
        Node left = nodes[first], right = nodes[second];
        if (left.f >= 0 && right.f >= 0)
            return crossTri(points, faces[left.f], faces[right.f]);
        if (left.f < 0 && right.f < 0)
            return intersects(points, bounds, left.l, right.l) || intersects(points, bounds, left.l, right.r)
                || intersects(points, bounds, left.r, right.l) || intersects(points, bounds, left.r, right.r);
        if (left.f < 0)
            return intersects(points, bounds, left.l, second) || intersects(points, bounds, left.r, second);
        return intersects(points, bounds, first, right.l) || intersects(points, bounds, first, right.r);
    }
};

extern "C" void run(const V* rest, const Face* faces, const int* labels, int count,
                    const V* sequence, int vertices, int frames, int* output) {
    Regions tree;
    tree.faces = faces;
    tree.labels = labels;
    tree.nodes.reserve(2 * count);
    for (int index = 0; index < count; ++index) {
        Face face = faces[index];
        V first = rest[face.a], second = rest[face.b], third = rest[face.c];
        tree.center.push_back({first.x + second.x + third.x, first.y + second.y + third.y,
                               first.z + second.z + third.z});
    }
    int roots[9];
    for (int group = 0; group < 9; ++group) {
        tree.idx.clear();
        for (int index = 0; index < count; ++index)
            if (labels[index] == group) tree.idx.push_back(index);
        roots[group] = tree.idx.empty() ? -1 : tree.build(0, tree.idx.size());
    }
    #pragma omp parallel
    {
        vector<Box> bounds(tree.nodes.size());
        #pragma omp for schedule(dynamic, 2)
        for (int frame = 0; frame < frames; ++frame) {
            const V* points = sequence + vertices * frame;
            for (int index = int(tree.nodes.size()) - 1; index >= 0; --index) {
                Node node = tree.nodes[index];
                if (node.f < 0) bounds[index] = mergebox(bounds[node.l], bounds[node.r]);
                else {
                    Face face = faces[node.f];
                    V first = points[face.a], second = points[face.b], third = points[face.c];
                    bounds[index] = mergebox(mergebox({first, first}, {second, second}), {third, third});
                }
            }
            for (int first = 0; first < 9; ++first) {
                for (int second = first + 1; second < 9; ++second) {
                    bool relevant = (first < 3 && (second < 3 || second >= 5)) ||
                                    (first >= 3 && (first % 2 != second % 2));
                    if (relevant && roots[first] >= 0 && roots[second] >= 0)
                        output[81 * frame + first * 9 + second] = tree.intersects(points, bounds.data(), roots[first], roots[second]);
                }
            }
        }
    }
}
