#ifndef GT_TRAJECTORY_MINIMAL_HPP
#define GT_TRAJECTORY_MINIMAL_HPP

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace gt_trajectory_minimal
{
struct Pose
{
    double timestamp = 0.0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
};

struct Match
{
    bool valid = false;
    bool interpolated = false;
    double query_time = 0.0;
    double t0 = 0.0;
    double t1 = 0.0;
    double alpha = 0.0;
    double nearest_dt = std::numeric_limits<double>::infinity();
    bool has_velocity = false;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Pose pose;
};

class Trajectory
{
public:
    bool loadTum(const std::string &path)
    {
        poses_.clear();
        std::ifstream input(path.c_str());
        if (!input.is_open()) return false;
        std::string line;
        while (std::getline(input, line))
        {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row(line);
            Pose pose;
            double qx, qy, qz, qw;
            if (!(row >> pose.timestamp >> pose.position.x() >> pose.position.y()
                      >> pose.position.z() >> qx >> qy >> qz >> qw)) continue;
            pose.orientation = Eigen::Quaterniond(qw, qx, qy, qz);
            if (!std::isfinite(pose.timestamp) || !pose.position.allFinite() ||
                !pose.orientation.coeffs().allFinite() || pose.orientation.norm() < 1e-12) continue;
            pose.orientation.normalize();
            poses_.push_back(pose);
        }
        std::sort(poses_.begin(), poses_.end(),
                  [](const Pose &a, const Pose &b) { return a.timestamp < b.timestamp; });
        poses_.erase(std::unique(poses_.begin(), poses_.end(),
                                [](const Pose &a, const Pose &b) {
                                    return std::fabs(a.timestamp - b.timestamp) < 1e-12;
                                }), poses_.end());
        return !poses_.empty();
    }

    Match lookup(double timestamp, double max_dt, bool interpolate) const
    {
        Match result;
        result.query_time = timestamp;
        if (poses_.empty() || !std::isfinite(timestamp)) return result;
        auto next = std::lower_bound(poses_.begin(), poses_.end(), timestamp,
                                     [](const Pose &pose, double t) { return pose.timestamp < t; });
        if (next == poses_.begin()) return nearest(timestamp, *next, max_dt);
        if (next == poses_.end()) return nearest(timestamp, poses_.back(), max_dt);
        const Pose &p1 = *next;
        const Pose &p0 = *(next - 1);
        const double d0 = std::fabs(timestamp - p0.timestamp);
        const double d1 = std::fabs(p1.timestamp - timestamp);
        result.nearest_dt = std::min(d0, d1);
        if (!interpolate) return nearest(timestamp, d0 <= d1 ? p0 : p1, max_dt);
        const double span = p1.timestamp - p0.timestamp;
        if (span <= 0.0 || result.nearest_dt > max_dt) return result;
        const double alpha = (timestamp - p0.timestamp) / span;
        result.valid = true;
        result.interpolated = true;
        result.t0 = p0.timestamp;
        result.t1 = p1.timestamp;
        result.alpha = alpha;
        result.pose.timestamp = timestamp;
        result.pose.position = (1.0 - alpha) * p0.position + alpha * p1.position;
        result.pose.orientation = p0.orientation.slerp(alpha, p1.orientation).normalized();
        result.has_velocity = true;
        result.velocity = (p1.position - p0.position) / span;
        return result;
    }

    size_t size() const { return poses_.size(); }

private:
    std::vector<Pose> poses_;

    static Match nearest(double timestamp, const Pose &pose, double max_dt)
    {
        Match result;
        result.query_time = timestamp;
        result.t0 = pose.timestamp;
        result.t1 = pose.timestamp;
        result.nearest_dt = std::fabs(timestamp - pose.timestamp);
        if (result.nearest_dt <= max_dt)
        {
            result.valid = true;
            result.pose = pose;
        }
        return result;
    }
};
}

#endif
