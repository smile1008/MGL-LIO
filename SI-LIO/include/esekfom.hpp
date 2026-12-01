#ifndef ESEKFOM_EKF_HPP1
#define ESEKFOM_EKF_HPP1

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <boost/bind.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "utility.h"

#include "use-ikfom.hpp"
#include <ikd-Tree/ikd_Tree.h>

//该hpp主要包含：广义加减法，前向传播主函数，计算特征点残差及其雅可比，ESKF主函数

const double epsi = 0.001; // ESKF迭代时，如果dx<epsi 认为收敛

namespace esekfom
{
	using namespace Eigen;

	struct compact_teacher_log_data
	{
		bool valid = false;
		state_ikfom x_prior;
		Eigen::Matrix<double, 18, 18> P_prior =
			Eigen::Matrix<double, 18, 18>::Identity();
		Eigen::MatrixXd H;
		Eigen::VectorXd h;
		Eigen::Matrix<double, 18, 1> Kh_original =
			Eigen::Matrix<double, 18, 1>::Zero();
		state_ikfom x_post;
		Eigen::Matrix<double, 18, 18> P_post =
			Eigen::Matrix<double, 18, 18>::Identity();
		Eigen::VectorXd feature;
		Eigen::Matrix<double, 18, 1> dx_post =
			Eigen::Matrix<double, 18, 1>::Zero();
		int effective_feature_num = 0;
	};

	// Minimal loader/inference path for the historical 436D -> 18D gate model.
	// Deliberately excludes confidence heads, geometry buckets, replay and
	// teacher-forcing code.
	class MlpGateModel
	{
	public:
		bool load(const std::string &path)
		{
			std::ifstream stream(path.c_str());
			if (!stream.is_open())
			{
				std::cerr << "[MlpGateModel] failed to open: " << path << std::endl;
				return false;
			}

			std::string token;
			if (!(stream >> token) || token != "SILIO_GATE_MLP_V1" ||
				!read_scalar(stream, "in_dim", input_dim_) ||
				!read_scalar(stream, "hidden", hidden_dim_) ||
				!read_scalar(stream, "layers", hidden_layers_))
				return false;

			if (!(stream >> token)) return false;
			if (token == "out_dim")
			{
				if (!(stream >> output_dim_) || !(stream >> token)) return false;
				if (token == "gate_mode")
				{
					if (!(stream >> gate_mode_) || !(stream >> token)) return false;
				}
			}
			else
			{
				output_dim_ = 18;
				gate_mode_ = "state18";
			}
			if (token != "gate_range" || !(stream >> gate_range_)) return false;
			if (input_dim_ != 436 || output_dim_ != 18 ||
				gate_mode_ != "state18" || hidden_dim_ <= 0 || hidden_layers_ <= 0)
			{
				std::cerr << "[MlpGateModel] expected 436D state18 model, got in="
					<< input_dim_ << " out=" << output_dim_
					<< " mode=" << gate_mode_ << std::endl;
				return false;
			}

			if (!read_vector(stream, "x_mean", input_mean_, input_dim_) ||
				!read_vector(stream, "x_std", input_std_, input_dim_))
				return false;

			linear_weights_.clear();
			linear_biases_.clear();
			layernorm_weights_.clear();
			layernorm_biases_.clear();
			for (int layer = 0; layer < hidden_layers_ + 1; ++layer)
			{
				Eigen::MatrixXd weight;
				Eigen::VectorXd bias;
				if (!read_matrix(stream, "linear_" + std::to_string(layer) + "_weight", weight) ||
					!read_vector_any(stream, "linear_" + std::to_string(layer) + "_bias", bias))
					return false;
				linear_weights_.push_back(weight);
				linear_biases_.push_back(bias);
				if (layer < hidden_layers_)
				{
					Eigen::VectorXd gamma, beta;
					if (!read_vector_any(stream, "layernorm_" + std::to_string(layer) + "_weight", gamma) ||
						!read_vector_any(stream, "layernorm_" + std::to_string(layer) + "_bias", beta))
						return false;
					layernorm_weights_.push_back(gamma);
					layernorm_biases_.push_back(beta);
				}
			}
			if (!(stream >> token) || token != "END") return false;

			loaded_ = true;
			std::cout << "[MlpGateModel] loaded minimal 436D state18 model: "
				<< path << std::endl;
			return true;
		}

		bool loaded() const { return loaded_; }

		bool predict(const Eigen::VectorXd &feature,
			Eigen::Matrix<double, 18, 1> &gate) const
		{
			if (!loaded_ || feature.rows() != input_dim_ || !feature.allFinite())
				return false;
			Eigen::VectorXd activation(input_dim_);
			for (int i = 0; i < input_dim_; ++i)
			{
				const double scale = std::fabs(input_std_(i)) < 1e-12 ? 1.0 : input_std_(i);
				activation(i) = (feature(i) - input_mean_(i)) / scale;
			}
			for (int layer = 0; layer < hidden_layers_; ++layer)
			{
				Eigen::VectorXd z = linear_weights_[layer] * activation + linear_biases_[layer];
				const double mean = z.mean();
				const double variance = (z.array() - mean).square().mean();
				z = (z.array() - mean) / std::sqrt(variance + 1e-5);
				z = z.array() * layernorm_weights_[layer].array() + layernorm_biases_[layer].array();
				for (int i = 0; i < z.rows(); ++i)
					z(i) = z(i) / (1.0 + std::exp(-z(i))); // SiLU
				activation.swap(z);
			}
			const Eigen::VectorXd raw =
				linear_weights_.back() * activation + linear_biases_.back();
			if (raw.rows() != 18 || !raw.allFinite()) return false;
			for (int i = 0; i < 18; ++i)
				gate(i) = 1.0 + gate_range_ * std::tanh(raw(i));
			const bool valid = gate.allFinite();
			if (valid)
			{
				static const char *diagnostic_path = std::getenv("SILIO_GATE_DIAG_PATH");
				if (diagnostic_path != nullptr && diagnostic_path[0] != '\0')
				{
					static std::ofstream diagnostic_stream(diagnostic_path, std::ios::out);
					static unsigned long diagnostic_sequence = 0;
					if (diagnostic_stream.is_open())
					{
						diagnostic_stream << ++diagnostic_sequence;
						diagnostic_stream << std::setprecision(17);
						for (int i = 0; i < 18; ++i)
							diagnostic_stream << ',' << gate(i);
						diagnostic_stream << '\n';
					}
				}
			}
			return valid;
		}

	private:
		template <typename T>
		static bool read_scalar(std::istream &stream, const std::string &name, T &value)
		{
			std::string token;
			return (stream >> token >> value) && token == name;
		}

		static bool read_header(std::istream &stream, const std::string &name,
			int &dimensions, std::vector<int> &shape)
		{
			std::string token;
			if (!(stream >> token >> dimensions) || token != name || dimensions <= 0)
				return false;
			shape.resize(dimensions);
			for (int i = 0; i < dimensions; ++i)
				if (!(stream >> shape[i])) return false;
			return true;
		}

		static bool read_vector_any(std::istream &stream, const std::string &name,
			Eigen::VectorXd &value)
		{
			int dimensions = 0;
			std::vector<int> shape;
			if (!read_header(stream, name, dimensions, shape) || dimensions != 1)
				return false;
			value.resize(shape[0]);
			for (int i = 0; i < value.rows(); ++i)
				if (!(stream >> value(i))) return false;
			return true;
		}

		static bool read_vector(std::istream &stream, const std::string &name,
			Eigen::VectorXd &value, int expected)
		{
			return read_vector_any(stream, name, value) && value.rows() == expected;
		}

		static bool read_matrix(std::istream &stream, const std::string &name,
			Eigen::MatrixXd &value)
		{
			int dimensions = 0;
			std::vector<int> shape;
			if (!read_header(stream, name, dimensions, shape) || dimensions != 2)
				return false;
			value.resize(shape[0], shape[1]);
			for (int row = 0; row < value.rows(); ++row)
				for (int col = 0; col < value.cols(); ++col)
					if (!(stream >> value(row, col))) return false;
			return true;
		}

		bool loaded_ = false;
		int input_dim_ = 0;
		int hidden_dim_ = 0;
		int hidden_layers_ = 0;
		int output_dim_ = 0;
		std::string gate_mode_;
		double gate_range_ = 0.5;
		Eigen::VectorXd input_mean_, input_std_;
		std::vector<Eigen::MatrixXd> linear_weights_;
		std::vector<Eigen::VectorXd> linear_biases_;
		std::vector<Eigen::VectorXd> layernorm_weights_;
		std::vector<Eigen::VectorXd> layernorm_biases_;
	};

	PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));		  //特征点在地图中对应的平面参数(平面的单位法向量,以及当前点到平面距离)
	PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1)); //有效特征点
	PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1)); //有效特征点对应点法相量
	bool point_selected_surf[100000] = {1};							  //判断是否是有效特征点

	struct dyn_share_datastruct
	{
		bool valid;												   //有效特征点数量是否满足要求
		bool converge;											   //迭代时，是否已经收敛
		Eigen::Matrix<double, Eigen::Dynamic, 1> h;				   //残差	(公式(14)中的z)
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> h_x; //雅可比矩阵H (公式(14)中的H)
	};

	class esekf
	{
	public:
		typedef Matrix<double, 18, 18> cov;				// 24X24的协方差矩阵
		typedef Matrix<double, 18, 1> vectorized_state; // 24X1的向量

		esekf(){};
		~esekf(){};

		state_ikfom get_x()
		{
			return x_;
		}

		cov get_P()
		{
			return P_;
		}

		cov get_frame_transition() const
		{
			return frame_transition_;
		}

		void reset_frame_transition()
		{
			frame_transition_.setIdentity();
		}

		void change_x(state_ikfom &input_state)
		{
			x_ = input_state;
		}

		void change_P(cov &input_cov)
		{
			P_ = input_cov;
		}

		bool load_mlp_gate_model(const std::string &path)
		{
			return mlp_gate_model_.load(path);
		}

		void set_mlp_gate_enable(bool enable)
		{
			mlp_gate_enable_ = enable;
		}

		//广义加法  公式(4)
		state_ikfom boxplus(state_ikfom x, Eigen::Matrix<double, 18, 1> f_)
		{
			state_ikfom x_r;
			// cout << "f_.block<3, 1>(0, 0): " << f_.block<3, 1>(0, 0) << endl;
			x_r.rot = x.rot * Sophus::SO3::exp(f_.block<3, 1>(0, 0));
			// cout << "---------------------------------------" << endl;
			x_r.pos = x.pos + f_.block<3, 1>(3, 0);
			x_r.vel = x.vel + f_.block<3, 1>(6, 0);
			x_r.bg = x.bg + f_.block<3, 1>(9, 0);
			x_r.ba = x.ba + f_.block<3, 1>(12, 0);
			x_r.grav = x.grav + f_.block<3, 1>(15, 0);
			// The 18D state increment does not contain the LiDAR-IMU
			// extrinsics. Preserve the calibrated values instead of silently
			// restoring the state defaults (identity rotation, zero translation).
			x_r.offset_R_L_I = x.offset_R_L_I;
			x_r.offset_T_L_I = x.offset_T_L_I;

			return x_r;
		}

		//前向传播  公式(4-8)
		void predict(double &dt, Eigen::Matrix<double, 12, 12> &Q, const input_ikfom &i_in)
		{
			Eigen::Matrix<double, 18, 1> f_ = get_f(x_, i_in);	  //公式(3)的f
			Eigen::Matrix<double, 18, 18> f_x_ = df_dx(x_, i_in, dt); //公式(7)的df/dx
			Eigen::Matrix<double, 18, 12> f_w_ = df_dw(x_, i_in, dt); //公式(7)的df/dw
			// Historical diagnostic metadata: accumulate the IMU transition
			// between consecutive LiDAR updates. It does not alter filtering.
			frame_transition_ = f_x_ * frame_transition_;
			// cout << "f_:\n" << f_.transpose() << endl;
			x_ = boxplus(x_, f_ * dt); //前向传播 公式(4)

			// f_x_ = Matrix<double, 18, 18>::Identity() + f_x_ * dt; //之前Fx矩阵里的项没加单位阵，没乘dt   这里补上

			// P_ = (f_x_)*P_ * (f_x_).transpose() + (dt * f_w_) * Q * (dt * f_w_).transpose(); //传播协方差矩阵，即公式(8)
			P_ = (f_x_)*P_ * (f_x_).transpose() + dt * dt * (f_w_) * Q * (f_w_).transpose(); //传播协方差矩阵，即公式(8)
		}

		//计算每个特征点的残差及H矩阵
		void h_share_model(dyn_share_datastruct &ekfom_data, PointCloudXYZI::Ptr &feats_down_body,
						   KD_TREE<PointType> &ikdtree, vector<PointVector> &Nearest_Points, bool extrinsic_est)
		{
			int feats_down_size = feats_down_body->points.size();
			laserCloudOri->clear();
			corr_normvect->clear();

#ifdef MP_EN
			omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for
#endif

			for (int i = 0; i < feats_down_size; i++) //遍历所有的特征点
			{
				PointType &point_body = feats_down_body->points[i];
				PointType point_world;
				
				V3D p_body(point_body.x, point_body.y, point_body.z);
				//把Lidar坐标系的点先转到IMU坐标系，再根据前向传播估计的位姿x，转到世界坐标系
				V3D p_global(x_.rot * (x_.offset_R_L_I * p_body + x_.offset_T_L_I) + x_.pos);
				point_world.x = p_global(0);
				point_world.y = p_global(1);
				point_world.z = p_global(2);
				point_world.intensity = point_body.intensity;

				vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
				auto &points_near = Nearest_Points[i]; // Nearest_Points[i]打印出来发现是按照离point_world距离，从小到大的顺序的vector

				double ta = omp_get_wtime();
				if (ekfom_data.converge)
				{
					//寻找point_world的最近邻的平面点
					ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
					//判断是否是有效匹配点，与loam系列类似，要求特征点最近邻的地图点数量>阈值，距离<阈值  满足条件的才置为true
					point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false
																																		: true;
				}
				if (!point_selected_surf[i])
					continue; //如果该点不满足条件  不进行下面步骤

				Matrix<float, 4, 1> pabcd;		//平面点信息
				point_selected_surf[i] = false; //将该点设置为无效点，用来判断是否满足条件
				//拟合平面方程ax+by+cz+d=0并求解点到平面距离
				if (esti_plane(pabcd, points_near, 0.1f))
				{
					float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3); //当前点到平面的距离
					float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());												   //如果残差大于经验阈值，则认为该点是有效点  简言之，距离原点越近的lidar点  要求点到平面的距离越苛刻

					if (s > 0.9) //如果残差大于阈值，则认为该点是有效点
					{
						point_selected_surf[i] = true;
						normvec->points[i].x = pabcd(0); //存储平面的单位法向量  以及当前点到平面距离
						normvec->points[i].y = pabcd(1);
						normvec->points[i].z = pabcd(2);
						normvec->points[i].intensity = pd2;
					}
				}
			}

			int effct_feat_num = 0; //有效特征点的数量
			for (int i = 0; i < feats_down_size; i++)
			{
				if (point_selected_surf[i]) //对于满足要求的点
				{
					laserCloudOri->points[effct_feat_num] = feats_down_body->points[i]; //把这些点重新存到laserCloudOri中
					corr_normvect->points[effct_feat_num] = normvec->points[i];			//存储这些点对应的法向量和到平面的距离
					effct_feat_num++;
				}
			}

			if (effct_feat_num < 1)
			{
				ekfom_data.valid = false;
				ROS_WARN("No Effective Points! \n");
				return;
			}

			// 雅可比矩阵H和残差向量的计算
			ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 18);
			ekfom_data.h.resize(effct_feat_num);

			for (int i = 0; i < effct_feat_num; i++)
			{
				V3D point_(laserCloudOri->points[i].x, laserCloudOri->points[i].y, laserCloudOri->points[i].z);
				M3D point_crossmat;
				point_crossmat << SKEW_SYM_MATRX(point_);
				V3D point_I_ = x_.offset_R_L_I * point_ + x_.offset_T_L_I;
				// M3D point_I_crossmat;
				// point_I_crossmat << SKEW_SYM_MATRX(point_I_);

				// 得到对应的平面的法向量
				const PointType &norm_p = corr_normvect->points[i];
				V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

				// 计算雅可比矩阵H
				// V3D C(x_.rot.matrix().transpose() * norm_vec);
				// V3D A(point_I_crossmat * C);
				V3D A = (-1) * norm_vec.transpose() * skewSymmetric(x_.rot.matrix() * point_I_ + x_.pos); // 单位化
				// if (extrinsic_est)
				// {
				// 	V3D B(point_crossmat * x_.offset_R_L_I.matrix().transpose() * C);
				// 	ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
				// }
				// else
				// {
					ekfom_data.h_x.block<1, 18>(i, 0) << VEC_FROM_ARRAY(A), norm_p.x, norm_p.y, norm_p.z, 0, 0, 0,
														0, 0, 0, 0, 0, 0, 0, 0, 0;
				// }

				//残差：点面距离
				ekfom_data.h(i) = -norm_p.intensity;
			}
		}

		//广义减法
		vectorized_state boxminus(state_ikfom x1, state_ikfom x2)
		{
			vectorized_state x_r = vectorized_state::Zero();

			x_r.block<3, 1>(0, 0) = Sophus::SO3(x2.rot.matrix().transpose() * x1.rot.matrix()).log();
			x_r.block<3, 1>(3, 0) = x1.pos - x2.pos;
			// x_r.block<3, 1>(6, 0) = Sophus::SO3(x2.offset_R_L_I.matrix().transpose() * x1.offset_R_L_I.matrix()).log();
			// x_r.block<3, 1>(9, 0) = x1.offset_T_L_I - x2.offset_T_L_I;
			x_r.block<3, 1>(6, 0) = x1.vel - x2.vel;
			x_r.block<3, 1>(9, 0) = x1.bg - x2.bg;
			x_r.block<3, 1>(12, 0) = x1.ba - x2.ba;
			x_r.block<3, 1>(15, 0) = x1.grav - x2.grav;

			return x_r;
		}

		// ESKF
		void update_iterated_dyn_share_modified(double R, PointCloudXYZI::Ptr &feats_down_body,
												KD_TREE<PointType> &ikdtree, vector<PointVector> &Nearest_Points, int maximum_iter, bool extrinsic_est, int &iter_count,
												compact_teacher_log_data *teacher_log = nullptr)
		{
			normvec->resize(int(feats_down_body->points.size()));

			dyn_share_datastruct dyn_share;
			dyn_share.valid = true;
			dyn_share.converge = true;
			int t = 0;
			state_ikfom x_propagated = x_; //这里的x_和P_分别是经过正向传播后的状态量和协方差矩阵，因为会先调用predict函数再调用这个函数
			cov P_propagated = P_;

			// vectorized_state dx_new = vectorized_state::Zero(); // 24X1的向量

			for (int i = -1; i < 0; i++) // maximum_iter是卡尔曼滤波的最大迭代次数
			{
				dyn_share.valid = true;
				double t00 = omp_get_wtime();
				// 计算雅克比，也就是点面残差的导数 H(代码里是h_x)
				h_share_model(dyn_share, feats_down_body, ikdtree, Nearest_Points, extrinsic_est);
				double t11 = omp_get_wtime();
				std::cout << "residual compute time (ms):  " << (t11 - t00) * 1000 << std::endl
						<< std::endl;

				if (!dyn_share.valid)
				{
					iter_count = i;
					continue;
				}

				// double t00 = omp_get_wtime();
				Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> K;
				auto H = dyn_share.h_x; //m*18
				int rows = H.rows();
				Eigen::Matrix<double, 18, 18> HTH = H.transpose() * H;
				K = (HTH / R + P_propagated.inverse()).inverse() * H.transpose() / R; //18*m
				Eigen::Matrix<double, 18, 1> Kh = K * dyn_share.h; //18*1
				double Kh_norm = Kh.norm();
				Eigen::Matrix<double, 8, 8> S = Eigen::Matrix<double, 8, 8>::Zero();
				S.block<3, 3>(0, 0) = skewSymmetric(Kh.block<3, 1>(0, 0));
				S.block<3, 1>(0, 3) = Kh.block<3, 1>(3, 0);
				S.block<3, 1>(0, 4) = Kh.block<3, 1>(6, 0);
				S.block<3, 1>(0, 5) = Kh.block<3, 1>(9, 0);
				S.block<3, 1>(0, 6) = Kh.block<3, 1>(12, 0);
				S.block<3, 1>(0, 7) = Kh.block<3, 1>(15, 0);
				Eigen::Matrix<double, 8, 8> EXPS = Eigen::Matrix<double, 8, 8>::Identity() +
													S + ((1 - cos(Kh_norm)) / (Kh_norm * Kh_norm)) * S * S +
													((Kh_norm - sin(Kh_norm)) / (Kh_norm * Kh_norm * Kh_norm)) * S * S * S;
				// cout << "here2" << endl;
				Eigen::Matrix<double, 8, 8> X_matrix = Eigen::Matrix<double, 8, 8>::Identity();
				X_matrix.block<3, 3>(0, 0) = x_propagated.rot.matrix();
				X_matrix.block<3, 1>(0, 3) = x_propagated.pos;
				X_matrix.block<3, 1>(0, 4) = x_propagated.vel;
				X_matrix.block<3, 1>(0, 5) = x_propagated.bg;
				X_matrix.block<3, 1>(0, 6) = x_propagated.ba;
				X_matrix.block<3, 1>(0, 7) = x_propagated.grav;

				
				Eigen::Matrix<double, 8, 8> newx_ = EXPS * X_matrix;
				// cout << "newx_" << endl;
				// cout << newx_ << endl;
				// cout << "here3" << endl;
				x_.rot = Sophus::SO3(newx_.block<3, 3>(0, 0));
				x_.pos = newx_.block<3, 1>(0, 3);
				x_.vel = newx_.block<3, 1>(0, 4);
				x_.bg = newx_.block<3, 1>(0, 5);
				x_.ba = newx_.block<3, 1>(0, 6);
				x_.grav = newx_.block<3, 1>(0, 7);
				x_.offset_R_L_I = x_propagated.offset_R_L_I;
				x_.offset_T_L_I = x_propagated.offset_T_L_I;

				const vectorized_state raw_dx = boxminus(x_, x_propagated);
				if (teacher_log != nullptr)
				{
					teacher_log->valid = build_mlp_feature(
						x_propagated, P_propagated, H, dyn_share.h,
						raw_dx, Kh, teacher_log->feature);
					teacher_log->x_prior = x_propagated;
					teacher_log->P_prior = P_propagated;
					teacher_log->H = H;
					teacher_log->h = dyn_share.h;
					teacher_log->Kh_original = Kh;
					teacher_log->x_post = x_;
					teacher_log->dx_post = raw_dx;
					teacher_log->effective_feature_num = rows;
				}
				if (mlp_gate_enable_ && mlp_gate_model_.loaded())
				{
					Eigen::Matrix<double, 18, 1> gate =
						Eigen::Matrix<double, 18, 1>::Ones();
					if (predict_mlp_gate(x_propagated, P_propagated, H,
						dyn_share.h, raw_dx, Kh, gate))
					{
						x_ = boxplus(x_propagated, gate.cwiseProduct(raw_dx));
					}
				}
				P_ = P_propagated - K * H * P_propagated; 
				if (teacher_log != nullptr)
					teacher_log->P_post = P_;
				// double t11 = omp_get_wtime();
				// std::cout << "Update time (ms):  " << (t11 - t00) * 1000 << std::endl
				// 		<< std::endl;
				iter_count = i;
			}
		}

		bool predict_mlp_gate(const state_ikfom &x_prior,
			const cov &P_prior,
			const Eigen::MatrixXd &H,
			const Eigen::VectorXd &h,
			const vectorized_state &dx_post,
			const vectorized_state &Kh_original,
			Eigen::Matrix<double, 18, 1> &gate) const
		{
			Eigen::VectorXd feature;
			return build_mlp_feature(x_prior, P_prior, H, h, dx_post,
				Kh_original, feature) && mlp_gate_model_.predict(feature, gate);
		}

		bool build_mlp_feature(const state_ikfom &x_prior,
			const cov &P_prior,
			const Eigen::MatrixXd &H,
			const Eigen::VectorXd &h,
			const vectorized_state &dx_post,
			const vectorized_state &Kh_original,
			Eigen::VectorXd &feature) const
		{
			if (H.cols() != 18 || H.rows() == 0 || h.rows() != H.rows())
				return false;
			feature.resize(436);
			int index = 0;
			append_state_without_pose(feature, index, x_prior);
			append_upper_triangle(feature, index, P_prior);

			Eigen::Matrix<double, 18, 1> covariance_diagonal;
			for (int i = 0; i < 18; ++i)
			{
				covariance_diagonal(i) = std::max(P_prior(i, i), 1e-18);
				feature(index++) = std::log(covariance_diagonal(i));
			}
			feature(index++) = P_prior.trace();

			const double count = static_cast<double>(H.rows());
			const cov HTH_per_feature = (H.transpose() * H / count).eval();
			const vectorized_state HTh_per_feature =
				(H.transpose() * h / count).eval();
			const cov covariance_scale = covariance_diagonal.cwiseSqrt().asDiagonal();
			const cov HTH_whitened =
				(covariance_scale * HTH_per_feature * covariance_scale).eval();
			const vectorized_state HTh_whitened =
				(covariance_scale * HTh_per_feature).eval();
			append_upper_triangle(feature, index, HTH_whitened);
			for (int i = 0; i < 18; ++i) feature(index++) = HTh_whitened(i);

			append_residual_statistics(feature, index, h, count);
			feature(index++) = std::log1p(count);
			feature(index++) = count;
			for (int i = 0; i < 18; ++i) feature(index++) = dx_post(i);
			for (int i = 0; i < 18; ++i) feature(index++) = Kh_original(i);
			feature(index++) = 1.0; // feature-mode marker used by the old 436D model

			return index == feature.rows() && feature.allFinite();
		}

		static void append_state_without_pose(Eigen::VectorXd &feature,
			int &index, const state_ikfom &state)
		{
			for (int i = 0; i < 3; ++i) feature(index++) = state.vel(i);
			for (int i = 0; i < 3; ++i) feature(index++) = state.bg(i);
			for (int i = 0; i < 3; ++i) feature(index++) = state.ba(i);
			for (int i = 0; i < 3; ++i) feature(index++) = state.grav(i);
		}

		template <typename MatrixType>
		static void append_upper_triangle(Eigen::VectorXd &feature,
			int &index, const MatrixType &matrix)
		{
			for (int row = 0; row < 18; ++row)
				for (int col = row; col < 18; ++col)
					feature(index++) = matrix(row, col);
		}

		static void append_residual_statistics(Eigen::VectorXd &feature,
			int &index, const Eigen::VectorXd &residual, const double count)
		{
			double sum = 0.0, absolute_sum = 0.0, square_sum = 0.0;
			double minimum = residual(0), maximum = residual(0);
			for (int i = 0; i < residual.rows(); ++i)
			{
				const double value = residual(i);
				sum += value;
				absolute_sum += std::fabs(value);
				square_sum += value * value;
				minimum = std::min(minimum, value);
				maximum = std::max(maximum, value);
			}
			const double mean = sum / count;
			double variance_sum = 0.0;
			for (int i = 0; i < residual.rows(); ++i)
			{
				const double centered = residual(i) - mean;
				variance_sum += centered * centered;
			}
			feature(index++) = mean;
			feature(index++) = std::sqrt(variance_sum / count);
			feature(index++) = absolute_sum / count;
			feature(index++) = std::sqrt(square_sum / count);
			feature(index++) = minimum;
			feature(index++) = maximum;
		}

	private:
		state_ikfom x_;
		cov P_ = cov::Identity();
		cov frame_transition_ = cov::Identity();
		bool mlp_gate_enable_ = false;
		MlpGateModel mlp_gate_model_;
	};

} // namespace esekfom

#endif //  ESEKFOM_EKF_HPP1
