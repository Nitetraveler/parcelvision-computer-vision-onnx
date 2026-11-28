"""Greedy nearest-centroid tracker with one-time line counting."""
import math


class CentroidTracker:
    def __init__(self, max_distance=30,
                 max_missed=5, line_x=160):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.line_x = line_x
        self.tracks = {}
        self.next_id = 0
        self.count = 0

    def update(self, centroids):
        centroids = list(centroids)
        unmatched = set(range(len(centroids)))

        for tid, track in list(self.tracks.items()):
            best = min(
                unmatched,
                key=lambda i: math.dist(track['c'], centroids[i]),
                default=None
            )

            if best is not None and math.dist(
                track['c'], centroids[best]
            ) <= self.max_distance:

                old_x = track['c'][0]
                new_c = centroids[best]

                if (not track['counted']
                    and old_x < self.line_x <= new_c[0]):

                    self.count += 1
                    track['counted'] = True

                track['c'] = new_c
                track['missed'] = 0
                unmatched.remove(best)

            else:
                track['missed'] += 1

                if track['missed'] > self.max_missed:
                    del self.tracks[tid]

        for i in sorted(unmatched):
            self.tracks[self.next_id] = {
                'c': centroids[i],
                'missed': 0,
                'counted': False
            }
            self.next_id += 1

        return {
            tid: track['c']
            for tid, track in self.tracks.items()
        }
