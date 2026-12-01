#ifndef SL_TRAINING_LOGGER_HPP
#define SL_TRAINING_LOGGER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "use-ikfom.hpp"

namespace sl_training
{

struct LoggerConfig
{
    bool enable = false;
    std::string path;
    bool save_H = true;
    bool save_P = true;
    int stride = 1;
    int max_rows = -1;
    int precision = 10;
    bool save_residual_buckets = true;
    bool save_geometry_buckets = false;
};

struct ResidualStats
{
    double mean = 0.0;
    double std = 0.0;
    double abs_mean = 0.0;
    double rmse = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct HTHStats
{
    Eigen::Matrix<double, 18, 18> matrix = Eigen::Matrix<double, 18, 18>::Zero();
    Eigen::Matrix<double, 18, 18> matrix_per_feature = Eigen::Matrix<double, 18, 18>::Zero();
    Eigen::Matrix<double, 18, 1> HTh = Eigen::Matrix<double, 18, 1>::Zero();
    Eigen::Matrix<double, 18, 1> HTh_per_feature = Eigen::Matrix<double, 18, 1>::Zero();
    Eigen::Matrix<double, 18, 1> eigenvalues = Eigen::Matrix<double, 18, 1>::Zero();
    double eig_min = 0.0;
    double eig_max = 0.0;
    double condition = 0.0;
    bool condition_valid = false;
};

struct Sample
{
    double timestamp = 0.0;
    double lidar_beg_time = 0.0;
    double lidar_end_time = 0.0;
    int frame_id = 0;
    int feats_down_size = 0;
    int effective_feature_num = 0;
    double R = 0.0;

    state_ikfom x_prior;
    Eigen::Matrix<double, 18, 18> P_prior = Eigen::Matrix<double, 18, 18>::Identity();
    Eigen::Matrix<double, 18, 18> Phi_from_prev = Eigen::Matrix<double, 18, 18>::Identity();
    Eigen::MatrixXd H;
    Eigen::VectorXd h;
    Eigen::Matrix<double, 18, 1> Kh_original = Eigen::Matrix<double, 18, 1>::Zero();
    state_ikfom x_post;
    Eigen::Matrix<double, 18, 18> P_post = Eigen::Matrix<double, 18, 18>::Identity();

    bool gt_valid = false;
    bool gt_interpolated = false;
    double gt_query_time = 0.0;
    double gt_t0 = 0.0;
    double gt_t1 = 0.0;
    double gt_alpha = 0.0;
    double gt_nearest_dt = 0.0;
    state_ikfom x_gt;

    bool teacher_force_enabled = false;
    bool teacher_force_applied = false;
    state_ikfom x_teacher_forced;

    bool geometry_buckets_valid = false;
    bool geometry_buckets_log_rbf = false;
    std::array<double, 4> geometry_bucket_rbf_centers_m{{5.451577, 14.861979, 23.203937, 43.733946}};
    double geometry_bucket_rbf_sigma_log = 0.45;
    std::array<Eigen::Matrix<double, 6, 6>, 12> geometry_bucket_HTH;
    std::array<Eigen::Matrix<double, 6, 1>, 12> geometry_bucket_HTh;
    std::array<Eigen::Matrix<double, 6, 1>, 12> geometry_bucket_Hsum;
    std::array<double, 12> geometry_bucket_hsum{};
    std::array<double, 12> geometry_bucket_h2sum{};
    std::array<double, 12> geometry_bucket_abs_hsum{};
    std::array<double, 12> geometry_bucket_count{};
};

class SLTrainingLogger
{
public:
    SLTrainingLogger() = default;
    ~SLTrainingLogger()
    {
        close();
    }

    bool open(const LoggerConfig &cfg)
    {
        close();
        cfg_ = cfg;
        if (cfg_.stride < 1)
            cfg_.stride = 1;
        if (cfg_.precision < 1)
            cfg_.precision = 10;
        enabled_ = false;
        if (!cfg_.enable)
            return false;

        ofs_.open(cfg_.path.c_str(), std::ios::out | std::ios::app);
        enabled_ = ofs_.is_open();
        if (enabled_)
        {
            ofs_ << std::setprecision(cfg_.precision);
        }
        return enabled_;
    }

    bool isEnabled() const
    {
        return enabled_ && ofs_.is_open();
    }

    bool shouldLog(int frame_id) const
    {
        return isEnabled() && (frame_id % cfg_.stride == 0);
    }

    void write(const Sample &sample)
    {
        if (!isEnabled())
            return;

        const ResidualStats residual_stats = computeResidualStats(sample.h);
        const HTHStats hth_stats = computeHTHStats(sample.H, sample.h);
        const int h_rows_to_save = rowsToSave(sample.h.rows());
        const int H_rows_to_save = rowsToSave(sample.H.rows());

        ofs_ << "{\"timestamp\":" << safe(sample.timestamp)
             << ",\"lidar_beg_time\":" << safe(sample.lidar_beg_time)
             << ",\"lidar_end_time\":" << safe(sample.lidar_end_time)
             << ",\"frame_id\":" << sample.frame_id
             << ",\"feats_down_size\":" << sample.feats_down_size
             << ",\"effective_feature_num\":" << sample.effective_feature_num
             << ",\"R\":" << safe(sample.R)
             << ",\"x_prior\":";
        writeState(ofs_, sample.x_prior);

        ofs_ << ",\"P_prior\":";
        writeMatrix18(ofs_, sample.P_prior, cfg_.save_P);

        ofs_ << ",\"Phi_from_prev\":";
        writeMatrix18(ofs_, sample.Phi_from_prev, true);

        ofs_ << ",\"H\":";
        writeMatrix(ofs_, sample.H, cfg_.save_H, H_rows_to_save);

        ofs_ << ",\"h\":";
        writeVector(ofs_, sample.h, h_rows_to_save);

        ofs_ << ",\"Kh_original\":";
        writeVector18(ofs_, sample.Kh_original);

        ofs_ << ",\"x_post\":";
        writeState(ofs_, sample.x_post);

        ofs_ << ",\"P_post\":";
        writeMatrix18(ofs_, sample.P_post, cfg_.save_P);

        ofs_ << ",\"gt\":{\"valid\":" << (sample.gt_valid ? "true" : "false")
             << ",\"interpolated\":" << (sample.gt_interpolated ? "true" : "false")
             << ",\"query_time\":" << safe(sample.gt_query_time)
             << ",\"t0\":" << safe(sample.gt_t0)
             << ",\"t1\":" << safe(sample.gt_t1)
             << ",\"alpha\":" << safe(sample.gt_alpha)
             << ",\"nearest_dt\":" << safe(sample.gt_nearest_dt)
             << ",\"x_gt\":";
        writeState(ofs_, sample.x_gt);
        ofs_ << "}";

        ofs_ << ",\"teacher_forcing\":{\"enabled\":" << (sample.teacher_force_enabled ? "true" : "false")
             << ",\"applied\":" << (sample.teacher_force_applied ? "true" : "false")
             << ",\"x_forced\":";
        writeState(ofs_, sample.x_teacher_forced);
        ofs_ << "}";

        ofs_ << ",\"residual_stats\":{\"mean\":" << safe(residual_stats.mean)
             << ",\"std\":" << safe(residual_stats.std)
             << ",\"abs_mean\":" << safe(residual_stats.abs_mean)
             << ",\"rmse\":" << safe(residual_stats.rmse)
             << ",\"min\":" << safe(residual_stats.min)
             << ",\"max\":" << safe(residual_stats.max)
             << "}";

        ofs_ << ",\"HTH\":{\"matrix\":";
        writeMatrix18(ofs_, hth_stats.matrix, true);
        ofs_ << ",\"matrix_per_feature\":";
        writeMatrix18(ofs_, hth_stats.matrix_per_feature, true);
        ofs_ << ",\"eigenvalues\":";
        writeVector18(ofs_, hth_stats.eigenvalues);
        ofs_ << ",\"eig_min\":" << safe(hth_stats.eig_min)
             << ",\"eig_max\":" << safe(hth_stats.eig_max)
             << ",\"condition\":" << safe(hth_stats.condition)
             << ",\"condition_valid\":" << (hth_stats.condition_valid ? "true" : "false")
             << "}";
        ofs_ << ",\"HTh\":";
        writeVector18(ofs_, hth_stats.HTh);
        ofs_ << ",\"HTh_per_feature\":";
        writeVector18(ofs_, hth_stats.HTh_per_feature);
        if (cfg_.save_residual_buckets)
        {
            ofs_ << ",\"residual_buckets\":";
            writeResidualBuckets(ofs_, sample.H, sample.h, 5);
        }
        if (cfg_.save_geometry_buckets)
        {
            ofs_ << ",\"geometry_buckets\":";
            writeGeometryBuckets(ofs_, sample);
        }
        ofs_ << "}\n";
        ofs_.flush();
    }

    void close()
    {
        if (ofs_.is_open())
            ofs_.close();
        enabled_ = false;
    }

private:
    LoggerConfig cfg_;
    std::ofstream ofs_;
    bool enabled_ = false;

    int rowsToSave(int rows) const
    {
        if (cfg_.max_rows < 0)
            return rows;
        return std::min(rows, cfg_.max_rows);
    }

    static double safe(double value)
    {
        return std::isfinite(value) ? value : 0.0;
    }

    static ResidualStats computeResidualStats(const Eigen::VectorXd &h)
    {
        ResidualStats stats;
        if (h.rows() == 0)
            return stats;

        stats.min = h(0);
        stats.max = h(0);
        double sum = 0.0;
        double abs_sum = 0.0;
        double sq_sum = 0.0;
        for (int i = 0; i < h.rows(); ++i)
        {
            const double value = h(i);
            sum += value;
            abs_sum += std::fabs(value);
            sq_sum += value * value;
            stats.min = std::min(stats.min, value);
            stats.max = std::max(stats.max, value);
        }
        const double n = static_cast<double>(h.rows());
        stats.mean = sum / n;
        stats.abs_mean = abs_sum / n;
        stats.rmse = std::sqrt(sq_sum / n);

        double var_sum = 0.0;
        for (int i = 0; i < h.rows(); ++i)
        {
            const double diff = h(i) - stats.mean;
            var_sum += diff * diff;
        }
        stats.std = std::sqrt(var_sum / n);
        return stats;
    }

    static HTHStats computeHTHStats(const Eigen::MatrixXd &H, const Eigen::VectorXd &h)
    {
        HTHStats stats;
        if (H.cols() != 18 || H.rows() == 0)
            return stats;

        stats.matrix = H.transpose() * H;
        const double feature_count = static_cast<double>(H.rows());
        stats.matrix_per_feature = stats.matrix / feature_count;
        if (h.rows() == H.rows())
        {
            stats.HTh = H.transpose() * h;
            stats.HTh_per_feature = stats.HTh / feature_count;
        }

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 18, 18>> solver(stats.matrix);
        if (solver.info() != Eigen::Success)
            return stats;

        stats.eigenvalues = solver.eigenvalues();
        stats.eig_min = stats.eigenvalues(0);
        stats.eig_max = stats.eigenvalues(17);
        const double eps = 1e-12;
        if (stats.eig_max > eps && stats.eig_min > eps)
        {
            stats.condition = stats.eig_max / stats.eig_min;
            stats.condition_valid = std::isfinite(stats.condition);
        }
        else
        {
            stats.condition = 1e30;
            stats.condition_valid = false;
        }
        return stats;
    }

    static ResidualStats computeResidualStatsForIndices(
        const Eigen::VectorXd &h, const std::vector<int> &indices)
    {
        ResidualStats stats;
        if (indices.empty())
            return stats;

        stats.min = h(indices[0]);
        stats.max = h(indices[0]);
        double sum = 0.0;
        double abs_sum = 0.0;
        double sq_sum = 0.0;
        for (const int idx : indices)
        {
            const double value = h(idx);
            sum += value;
            abs_sum += std::fabs(value);
            sq_sum += value * value;
            stats.min = std::min(stats.min, value);
            stats.max = std::max(stats.max, value);
        }
        const double n = static_cast<double>(indices.size());
        stats.mean = sum / n;
        stats.abs_mean = abs_sum / n;
        stats.rmse = std::sqrt(sq_sum / n);

        double var_sum = 0.0;
        for (const int idx : indices)
        {
            const double diff = h(idx) - stats.mean;
            var_sum += diff * diff;
        }
        stats.std = std::sqrt(var_sum / n);
        return stats;
    }

    static void writeResidualStats(std::ostream &os, const ResidualStats &stats)
    {
        os << "{\"mean\":" << safe(stats.mean)
           << ",\"std\":" << safe(stats.std)
           << ",\"abs_mean\":" << safe(stats.abs_mean)
           << ",\"rmse\":" << safe(stats.rmse)
           << ",\"min\":" << safe(stats.min)
           << ",\"max\":" << safe(stats.max)
           << "}";
    }

    static void writeResidualBuckets(
        std::ostream &os, const Eigen::MatrixXd &H, const Eigen::VectorXd &h,
        int bucket_count)
    {
        os << "{\"type\":\"abs_residual_quantile\",\"bucket_count\":" << bucket_count
           << ",\"buckets\":";
        writeArrayPrefix(os);
        if (H.cols() != 18 || H.rows() == 0 || h.rows() != H.rows() ||
            bucket_count <= 0)
        {
            writeArraySuffix(os);
            os << "}";
            return;
        }

        std::vector<double> abs_residuals(h.rows());
        for (int i = 0; i < h.rows(); ++i)
            abs_residuals[i] = std::fabs(h(i));
        std::sort(abs_residuals.begin(), abs_residuals.end());

        std::vector<double> thresholds;
        thresholds.reserve(std::max(0, bucket_count - 1));
        for (int b = 1; b < bucket_count; ++b)
        {
            const int idx = std::min<int>(
                h.rows() - 1,
                static_cast<int>(std::ceil(
                    (static_cast<double>(b) / bucket_count) * h.rows())) -
                    1);
            thresholds.push_back(abs_residuals[std::max(0, idx)]);
        }

        std::vector<std::vector<int>> indices(bucket_count);
        for (int i = 0; i < h.rows(); ++i)
        {
            const double value = std::fabs(h(i));
            int bucket = 0;
            while (bucket < bucket_count - 1 && value > thresholds[bucket])
                ++bucket;
            indices[bucket].push_back(i);
        }

        for (int b = 0; b < bucket_count; ++b)
        {
            if (b)
                os << ",";
            Eigen::Matrix<double, 18, 18> HTH =
                Eigen::Matrix<double, 18, 18>::Zero();
            Eigen::Matrix<double, 18, 1> HTh =
                Eigen::Matrix<double, 18, 1>::Zero();
            for (const int idx : indices[b])
            {
                const Eigen::Matrix<double, 18, 1> row =
                    H.row(idx).transpose();
                HTH.noalias() += row * row.transpose();
                HTh.noalias() += row * h(idx);
            }
            const ResidualStats stats =
                computeResidualStatsForIndices(h, indices[b]);
            double abs_min = 0.0;
            double abs_max = 0.0;
            if (!indices[b].empty())
            {
                abs_min = std::fabs(h(indices[b][0]));
                abs_max = abs_min;
                for (const int idx : indices[b])
                {
                    const double abs_value = std::fabs(h(idx));
                    abs_min = std::min(abs_min, abs_value);
                    abs_max = std::max(abs_max, abs_value);
                }
            }

            os << "{\"index\":" << b
               << ",\"count\":" << indices[b].size()
               << ",\"abs_residual_min\":"
               << safe(abs_min)
               << ",\"abs_residual_max\":"
               << safe(abs_max)
               << ",\"residual_stats\":";
            writeResidualStats(os, stats);
            os << ",\"HTH\":";
            writeMatrix18(os, HTH, true);
            os << ",\"HTh\":";
            writeVector18(os, HTh);
            os << "}";
        }
        writeArraySuffix(os);
        os << "}";
    }

    static void writeGeometryBuckets(std::ostream &os, const Sample &sample)
    {
        os << "{\"type\":\"dominant_body_normal_axis_x_"
           << (sample.geometry_buckets_log_rbf ? "log_range_rbf4" : "lidar_range")
           << "\""
           << ",\"normal_axes\":[\"x\",\"y\",\"z\"]";
        if (sample.geometry_buckets_log_rbf)
        {
            os << ",\"rbf_centers_m\":[";
            for (int i = 0; i < 4; ++i)
            {
                if (i) os << ",";
                os << safe(sample.geometry_bucket_rbf_centers_m[i]);
            }
            os << "]"
               << ",\"rbf_coordinate\":\"log1p_range_m\""
               << ",\"rbf_sigma_log\":" << safe(sample.geometry_bucket_rbf_sigma_log)
               << ",\"normalized\":true";
        }
        else
        {
            os << ",\"range_edges_m\":[10,25,50]";
        }
        os
           << ",\"valid\":" << (sample.geometry_buckets_valid ? "true" : "false")
           << ",\"buckets\":";
        writeArrayPrefix(os);
        if (sample.geometry_buckets_valid)
        {
            for (int bucket = 0; bucket < 12; ++bucket)
            {
                if (bucket)
                    os << ",";
                os << "{\"index\":" << bucket
                   << ",\"normal_axis\":" << (bucket / 4)
                   << ",\"range_bin\":" << (bucket % 4)
                   << ",\"count\":" << sample.geometry_bucket_count[bucket]
                   << ",\"HTH6\":";
                writeMatrix6(os, sample.geometry_bucket_HTH[bucket]);
                os << ",\"HTh6\":";
                writeVector6(os, sample.geometry_bucket_HTh[bucket]);
                os << ",\"Hsum6_canonical\":";
                writeVector6(os, sample.geometry_bucket_Hsum[bucket]);
                os << ",\"hsum_canonical\":" << safe(sample.geometry_bucket_hsum[bucket])
                   << ",\"h2sum\":" << safe(sample.geometry_bucket_h2sum[bucket])
                   << ",\"abs_hsum\":" << safe(sample.geometry_bucket_abs_hsum[bucket]);
                os << "}";
            }
        }
        writeArraySuffix(os);
        os << "}";
    }

    static void writeArrayPrefix(std::ostream &os)
    {
        os << "[";
    }

    static void writeArraySuffix(std::ostream &os)
    {
        os << "]";
    }

    static void writeVector3(std::ostream &os, const Eigen::Vector3d &v)
    {
        writeArrayPrefix(os);
        for (int i = 0; i < 3; ++i)
        {
            if (i)
                os << ",";
            os << safe(v(i));
        }
        writeArraySuffix(os);
    }

    static void writeMatrix3(std::ostream &os, const Eigen::Matrix3d &m)
    {
        writeArrayPrefix(os);
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                if (r || c)
                    os << ",";
                os << safe(m(r, c));
            }
        }
        writeArraySuffix(os);
    }

    static void writeQuaternion(std::ostream &os, const Sophus::SO3 &rot)
    {
        Eigen::Quaterniond q(rot.matrix());
        writeArrayPrefix(os);
        os << safe(q.x()) << "," << safe(q.y()) << "," << safe(q.z()) << "," << safe(q.w());
        writeArraySuffix(os);
    }

    static void writeState(std::ostream &os, const state_ikfom &x)
    {
        os << "{\"rot\":";
        writeMatrix3(os, x.rot.matrix());
        os << ",\"quat_xyzw\":";
        writeQuaternion(os, x.rot);
        os << ",\"pos\":";
        writeVector3(os, x.pos);
        os << ",\"vel\":";
        writeVector3(os, x.vel);
        os << ",\"bg\":";
        writeVector3(os, x.bg);
        os << ",\"ba\":";
        writeVector3(os, x.ba);
        os << ",\"grav\":";
        writeVector3(os, x.grav);
        os << ",\"offset_R_L_I\":";
        writeMatrix3(os, x.offset_R_L_I.matrix());
        os << ",\"offset_T_L_I\":";
        writeVector3(os, x.offset_T_L_I);
        os << "}";
    }

    static void writeMatrix(std::ostream &os, const Eigen::MatrixXd &m, bool save_data, int rows_to_save)
    {
        os << "{\"rows\":" << m.rows() << ",\"cols\":" << m.cols()
           << ",\"saved_rows\":" << (save_data ? rows_to_save : 0)
           << ",\"saved\":" << (save_data ? "true" : "false")
           << ",\"data\":";
        writeArrayPrefix(os);
        if (save_data)
        {
            bool first = true;
            for (int r = 0; r < rows_to_save; ++r)
            {
                for (int c = 0; c < m.cols(); ++c)
                {
                    if (!first)
                        os << ",";
                    os << safe(m(r, c));
                    first = false;
                }
            }
        }
        writeArraySuffix(os);
        os << "}";
    }

    static void writeMatrix18(std::ostream &os, const Eigen::Matrix<double, 18, 18> &m, bool save_data)
    {
        os << "{\"rows\":18,\"cols\":18,\"saved\":" << (save_data ? "true" : "false")
           << ",\"data\":";
        writeArrayPrefix(os);
        if (save_data)
        {
            bool first = true;
            for (int r = 0; r < 18; ++r)
            {
                for (int c = 0; c < 18; ++c)
                {
                    if (!first)
                        os << ",";
                    os << safe(m(r, c));
                    first = false;
                }
            }
        }
        writeArraySuffix(os);
        os << "}";
    }

    static void writeMatrix6(std::ostream &os, const Eigen::Matrix<double, 6, 6> &m)
    {
        writeArrayPrefix(os);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c)
            {
                if (r || c)
                    os << ",";
                os << safe(m(r, c));
            }
        writeArraySuffix(os);
    }

    static void writeVector6(std::ostream &os, const Eigen::Matrix<double, 6, 1> &v)
    {
        writeArrayPrefix(os);
        for (int i = 0; i < 6; ++i)
        {
            if (i)
                os << ",";
            os << safe(v(i));
        }
        writeArraySuffix(os);
    }

    static void writeVector(std::ostream &os, const Eigen::VectorXd &v, int rows_to_save)
    {
        os << "{\"rows\":" << v.rows() << ",\"saved_rows\":" << rows_to_save << ",\"data\":";
        writeArrayPrefix(os);
        for (int i = 0; i < rows_to_save; ++i)
        {
            if (i)
                os << ",";
            os << safe(v(i));
        }
        writeArraySuffix(os);
        os << "}";
    }

    static void writeVector18(std::ostream &os, const Eigen::Matrix<double, 18, 1> &v)
    {
        writeArrayPrefix(os);
        for (int i = 0; i < 18; ++i)
        {
            if (i)
                os << ",";
            os << safe(v(i));
        }
        writeArraySuffix(os);
    }
};

} // namespace sl_training

#endif // SL_TRAINING_LOGGER_HPP
