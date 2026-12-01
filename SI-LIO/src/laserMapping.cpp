#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <algorithm>
#include <iomanip>
#include <csignal>
#include <unistd.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <std_msgs/Header.h>
#include <livox_ros_driver/CustomMsg.h>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>

#include "IMU_Processing.hpp"
#include "gt_trajectory_minimal.hpp"
#include "sl_training_logger.hpp"

#define INIT_TIME (0.1)
#define LASER_POINT_COV (0.001)
#define PUBFRAME_PERIOD (20)

/*** Time Log Variables ***/
int add_point_size = 0, kdtree_delete_counter = 0;
bool pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
bool mlp_gate_enable = false;
bool deterministic_runtime_enable = false;
bool deterministic_input_ack_enable = false;
bool deterministic_replay_barrier_enable = false;
bool compact_teacher_enable = false;
int compact_teacher_interval = 1;
bool compact_teacher_interpolate = true;
bool compact_teacher_require_gt_for_mapping = true;
bool compact_teacher_bias_reference_enable = false;
bool compact_teacher_gravity_reference_enable = false;
int frame_count = 0;
double all_time = 0.0;
double all_update_time = 0.0;
string traj_log_file, mlp_gate_model_path;
string compact_teacher_path, compact_teacher_gt_path;
string compact_teacher_bias_reference_path;
string compact_pure_bias_log_path;
std::ofstream compact_pure_bias_log_stream;
double compact_teacher_gt_max_time_diff = 0.05;
gt_trajectory_minimal::Trajectory compact_teacher_gt;
sl_training::SLTrainingLogger compact_teacher_logger;
size_t compact_teacher_rows = 0;
struct CompactTeacherBiasReference
{
    double timestamp = 0.0;
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d grav = Eigen::Vector3d::Zero();
    bool has_gravity = false;
};
std::unordered_map<int, CompactTeacherBiasReference>
    compact_teacher_bias_references;
vector<int> iter_counts;
vector<double> update_time_vec;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int scan_count = 0, publish_count = 0;
int feats_down_size = 0, NUM_MAX_ITERATIONS = 0, pcd_save_interval = -1, pcd_index = 0;

bool lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;

vector<BoxPointType> cub_needrm;
vector<PointVector> Nearest_Points;
vector<double> extrinT(3, 0.0);
vector<double> extrinR(9, 0.0);
deque<double> time_buffer;
deque<PointCloudXYZI::Ptr> lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;
deque<double> deterministic_replay_barrier_times;

ros::Publisher deterministic_input_ack_pub;
ros::Publisher deterministic_processed_ack_pub;

void publish_deterministic_input_ack(const std::string &kind,
                                     const ros::Time &stamp)
{
    if (!deterministic_input_ack_enable)
        return;
    std_msgs::Header ack;
    ack.stamp = stamp;
    ack.frame_id = kind;
    deterministic_input_ack_pub.publish(ack);
}

struct DeterministicProcessedAckGuard
{
    bool enabled = false;
    double timestamp = 0.0;

    ~DeterministicProcessedAckGuard()
    {
        if (!enabled)
            return;
        std_msgs::Header ack;
        ack.stamp = ros::Time().fromSec(timestamp);
        ack.frame_id = "processed";
        deterministic_processed_ack_pub.publish(ack);
    }
};

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());  //畸变纠正后降采样的单帧点云，lidar系
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI()); //畸变纠正后降采样的单帧点云，W系

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;

esekfom::esekf kf;

state_ikfom state_point;
Eigen::Vector3d pos_lid; //估计的W系下的位置

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg)
{
    mtx_buffer.lock();
    scan_count++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    publish_deterministic_input_ack("lidar", msg->header.stamp);
}

double timediff_lidar_wrt_imu = 0.0;
bool timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver::CustomMsg::ConstPtr &msg)
{
    mtx_buffer.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count++;
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }
    last_timestamp_lidar = msg->header.stamp.toSec();

    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty())
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n", last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);

    mtx_buffer.unlock();
    sig_buffer.notify_all();
    publish_deterministic_input_ack("lidar", msg->header.stamp);
}

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in)
{
    publish_count++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp =
            ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    publish_deterministic_input_ack("imu", msg_in->header.stamp);
}

void deterministic_replay_barrier_cbk(const std_msgs::Header::ConstPtr &msg)
{
    if (!deterministic_replay_barrier_enable)
        return;
    deterministic_replay_barrier_times.push_back(msg->stamp.toSec());
    publish_deterministic_input_ack("barrier", msg->stamp);
}

double lidar_mean_scantime = 0.0;
int scan_num = 0;
//把当前要处理的LIDAR和IMU数据打包到meas
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty())
    {
        return false;
    }

    /*** push a lidar scan ***/
    if (!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 5) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;  //注意curvature中存储的是相对第一个点的时间
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)  //如果最新的imu时间戳都<雷达最终的时间，证明还没有收集足够的imu数据，break
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if (imu_time > lidar_end_time)
            break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

void pointBodyToWorld(PointType const *const pi, PointType *const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot.matrix() * (state_point.offset_R_L_I.matrix() * p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template <typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot.matrix() * (state_point.offset_R_L_I.matrix() * p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

BoxPointType LocalMap_Points;      // ikd-tree地图立方体的2个角点
bool Localmap_Initialized = false; // 局部地图是否初始化
void lasermap_fov_segment()
{
    cub_needrm.clear(); // 清空需要移除的区域
    kdtree_delete_counter = 0;

    V3D pos_LiD = pos_lid; // W系下位置
    //初始化局部地图范围，以pos_LiD为中心,长宽高均为cube_len
    if (!Localmap_Initialized)
    {
        for (int i = 0; i < 3; i++)
        {
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }

    //各个方向上pos_LiD与局部地图边界的距离
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++)
    {
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        // 与某个方向上的边界距离（1.5*300m）太小，标记需要移除need_move(FAST-LIO2论文Fig.3)
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE)
            need_move = true;
    }
    if (!need_move)
        return; //如果不需要，直接返回，不更改局部地图

    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    //需要移动的距离
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD - 1)));
    for (int i = 0; i < 3; i++)
    {
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE)
        {
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
        else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE)
        {
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);

    if (cub_needrm.size() > 0)
        kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm); //删除指定范围内的点
}

void RGBpointBodyLidarToIMU(PointType const *const pi, PointType *const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I.matrix() * p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

//根据最新估计位姿  增量添加点云到map
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        //转换到世界坐标系
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));

        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType mid_point; //点所在体素的中心
            mid_point.x = floor(feats_down_world->points[i].x / filter_size_map_min) * filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y / filter_size_map_min) * filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z / filter_size_map_min) * filter_size_map_min + 0.5 * filter_size_map_min;
            float dist = calc_dist(feats_down_world->points[i], mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min)
            {
                PointNoNeedDownsample.push_back(feats_down_world->points[i]); //如果距离最近的点都在体素外，则该点不需要Downsample
                continue;
            }
            for (int j = 0; j < NUM_MATCH_POINTS; j++)
            {
                if (points_near.size() < NUM_MATCH_POINTS)
                    break;
                if (calc_dist(points_near[j], mid_point) < dist) //如果近邻点距离 < 当前点距离，不添加该点
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add)
                PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false);
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher &pubLaserCloudFull_)
{
    if (scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld(
            new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            pointBodyToWorld(&laserCloudFullRes->points[i],
                             &laserCloudWorld->points[i]);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull_.publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld(
            new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            pointBodyToWorld(&feats_undistort->points[i],
                             &laserCloudWorld->points[i]);
        }

        static int scan_wait_num = 0;
        scan_wait_num++;

        if (scan_wait_num % 4 == 0)
            *pcl_wait_save += *laserCloudWorld;

        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0 && scan_wait_num >= pcd_save_interval)
        {
            pcd_index++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher &pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i],
                               &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_map(const ros::Publisher &pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

template <typename T>
void set_posestamp(T &out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);

    auto q_ = Eigen::Quaterniond(state_point.rot.matrix());
    out.pose.orientation.x = q_.coeffs()[0];
    out.pose.orientation.y = q_.coeffs()[1];
    out.pose.orientation.z = q_.coeffs()[2];
    out.pose.orientation.w = q_.coeffs()[3];
}

void publish_odometry(const ros::Publisher &pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);

    auto P = kf.get_P();
    for (int i = 0; i < 6; i++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i * 6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i * 6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i * 6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i * 6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i * 6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i * 6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform transform;
    tf::Quaternion q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x,
                                    odomAftMapped.pose.pose.position.y,
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation(q);
    br.sendTransform(tf::StampedTransform(transform, odomAftMapped.header.stamp, "camera_init", "body"));
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    // static int jjj = 0;
    // jjj++;
    // if (jjj % 10 == 0)
    // {
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    // }
}

bool load_compact_teacher_bias_references(const string &path)
{
    compact_teacher_bias_references.clear();
    std::ifstream stream(path.c_str());
    if (!stream.is_open())
    {
        ROS_ERROR_STREAM("Cannot open compact teacher bias reference: " << path);
        return false;
    }

    string line;
    size_t parsed_rows = 0;
    size_t invalid_rows = 0;
    while (std::getline(stream, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        const bool is_header = line.find("frame_id") != string::npos;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream values(line);
        int reference_frame = 0;
        CompactTeacherBiasReference reference;
        if (!(values >> reference_frame >> reference.timestamp
              >> reference.bg.x() >> reference.bg.y() >> reference.bg.z()
              >> reference.ba.x() >> reference.ba.y() >> reference.ba.z()))
        {
            if (!is_header)
                ++invalid_rows;
            continue;
        }
        reference.has_gravity = static_cast<bool>(
            values >> reference.grav.x() >> reference.grav.y()
                   >> reference.grav.z());
        if (reference_frame < 1 || !std::isfinite(reference.timestamp) ||
            !reference.bg.allFinite() || !reference.ba.allFinite() ||
            (reference.has_gravity && !reference.grav.allFinite()) ||
            (compact_teacher_gravity_reference_enable &&
             !reference.has_gravity))
        {
            ++invalid_rows;
            continue;
        }
        // Preserve the historical loader semantics: when a frame has both a
        // pre-update and post-update record, the later CSV row wins.
        compact_teacher_bias_references[reference_frame] = reference;
        ++parsed_rows;
    }
    ROS_INFO_STREAM("Loaded compact teacher pure-state references: rows="
        << parsed_rows << " unique_frames="
        << compact_teacher_bias_references.size() << " invalid_rows="
        << invalid_rows << " path=" << path);
    return !compact_teacher_bias_references.empty() && invalid_rows == 0;
}

state_ikfom make_compact_teacher_state(
    const state_ikfom &current,
    const gt_trajectory_minimal::Match &match)
{
    // Historical nominal protocol: GT pose and finite-difference velocity are
    // injected directly. Bias, gravity, covariance and extrinsics are carried.
    state_ikfom forced = current;
    forced.rot = Sophus::SO3(match.pose.orientation.toRotationMatrix());
    forced.pos = match.pose.position;
    if (match.has_velocity) forced.vel = match.velocity;
    if (compact_teacher_bias_reference_enable ||
        compact_teacher_gravity_reference_enable)
    {
        const auto reference = compact_teacher_bias_references.find(frame_count);
        if (reference != compact_teacher_bias_references.end())
        {
            if (compact_teacher_bias_reference_enable)
            {
                forced.bg = reference->second.bg;
                forced.ba = reference->second.ba;
            }
            if (compact_teacher_gravity_reference_enable &&
                reference->second.has_gravity)
                forced.grav = reference->second.grav;
        }
        else if (frame_count >= 3)
        {
            ROS_ERROR_THROTTLE(5.0,
                "Missing compact teacher pure-state reference for frame_id=%d",
                frame_count);
        }
    }
    return forced;
}

void apply_compact_teacher_state(const state_ikfom &forced)
{
    state_point = forced;
    kf.change_x(state_point);
    pos_lid = state_point.pos +
        state_point.rot.matrix() * state_point.offset_T_L_I;
}

void write_compact_teacher_row(
    double timestamp,
    int frame_id,
    int downsampled_points,
    const esekfom::compact_teacher_log_data &log,
    const state_ikfom &x_gt,
    const gt_trajectory_minimal::Match &match,
    const Eigen::Matrix<double, 18, 18> &phi_from_prev,
    bool reset_after_frame)
{
    if (!compact_teacher_logger.isEnabled() || !log.valid)
        return;
    sl_training::Sample sample;
    sample.timestamp = timestamp;
    sample.lidar_beg_time = Measures.lidar_beg_time;
    sample.lidar_end_time = Measures.lidar_end_time;
    sample.frame_id = frame_id;
    sample.feats_down_size = downsampled_points;
    sample.effective_feature_num = log.effective_feature_num;
    sample.R = LASER_POINT_COV;
    sample.x_prior = log.x_prior;
    sample.P_prior = log.P_prior;
    sample.Phi_from_prev = phi_from_prev;
    sample.H = log.H;
    sample.h = log.h;
    sample.Kh_original = log.Kh_original;
    sample.x_post = log.x_post;
    sample.P_post = log.P_post;
    sample.gt_valid = match.valid;
    sample.gt_interpolated = match.interpolated;
    sample.gt_query_time = match.query_time;
    sample.gt_t0 = match.t0;
    sample.gt_t1 = match.t1;
    sample.gt_alpha = match.alpha;
    sample.gt_nearest_dt = match.nearest_dt;
    sample.x_gt = x_gt;
    sample.teacher_force_enabled = true;
    sample.teacher_force_applied = reset_after_frame;
    sample.x_teacher_forced = x_gt;
    compact_teacher_logger.write(sample);
    ++compact_teacher_rows;
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh("~");

    nh.param<bool>("publish/path_en", path_en, true);
    nh.param<bool>("publish/scan_publish_en", scan_pub_en, true);            // 是否发布当前正在扫描的点云的topic
    nh.param<bool>("publish/dense_publish_en", dense_pub_en, true);          // 是否发布经过运动畸变校正注册到IMU坐标系的点云的topic
    nh.param<bool>("publish/scan_bodyframe_pub_en", scan_body_pub_en, true); // 是否发布经过运动畸变校正注册到IMU坐标系的点云的topic，需要该变量和上一个变量同时为true才发布
    nh.param<int>("max_iteration", NUM_MAX_ITERATIONS, 4);                   // 卡尔曼滤波的最大迭代次数
    nh.param<string>("map_file_path", map_file_path, "");                    // 地图保存路径
    nh.param<string>("common/lid_topic", lid_topic, "/livox/lidar");         // 雷达点云topic名称
    nh.param<string>("common/imu_topic", imu_topic, "/livox/imu");           // IMU的topic名称
    nh.param<bool>("common/time_sync_en", time_sync_en, false);              // 是否需要时间同步，只有当外部未进行时间同步时设为true
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner", filter_size_corner_min, 0.5); // VoxelGrid降采样时的体素大小
    nh.param<double>("filter_size_surf", filter_size_surf_min, 0.5);
    nh.param<double>("filter_size_map", filter_size_map_min, 0.5);
    nh.param<double>("cube_side_length", cube_len, 200);    // 地图的局部区域的长度（FastLio2论文中有解释）
    nh.param<float>("mapping/det_range", DET_RANGE, 300.f); // 激光雷达的最大探测范围
    nh.param<double>("mapping/fov_degree", fov_deg, 180);
    nh.param<double>("mapping/gyr_cov", gyr_cov, 0.1);               // IMU陀螺仪的协方差
    nh.param<double>("mapping/acc_cov", acc_cov, 0.1);               // IMU加速度计的协方差
    nh.param<double>("mapping/b_gyr_cov", b_gyr_cov, 0.0001);        // IMU陀螺仪偏置的协方差
    nh.param<double>("mapping/b_acc_cov", b_acc_cov, 0.0001);        // IMU加速度计偏置的协方差
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);        // 最小距离阈值，即过滤掉0～blind范围内的点云
    nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA); // 激光雷达的类型
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);       // 激光雷达扫描的线数（livox avia为6线）
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);           // 采样间隔，即每隔point_filter_num个点取1个点
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false); // 是否提取特征点（FAST_LIO2默认不进行特征点提取）
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false); // 是否将点云地图保存到PCD文件
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>()); // 雷达相对于IMU的外参T（即雷达在IMU坐标系中的坐标）
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>()); // 雷达相对于IMU的外参R
    nh.param<string>("save_path", traj_log_file, "~/traj_log.txt"); // 雷达相对于IMU的外参R
    nh.param<bool>("mlp_gate/enable", mlp_gate_enable, false);
    nh.param<string>("mlp_gate/model_path", mlp_gate_model_path, string(""));
    nh.param<bool>("deterministic/runtime_enable", deterministic_runtime_enable, false);
    nh.param<bool>("deterministic/input_ack_enable", deterministic_input_ack_enable, false);
    nh.param<bool>("deterministic/replay_barrier_enable",
                   deterministic_replay_barrier_enable, false);
    nh.param<bool>("compact_teacher/enable", compact_teacher_enable, false);
    nh.param<int>("compact_teacher/interval", compact_teacher_interval, 1);
    if (compact_teacher_interval < 1)
    {
        ROS_FATAL("compact_teacher/interval must be positive");
        return 2;
    }
    nh.param<string>("compact_teacher/path", compact_teacher_path, string(""));
    nh.param<string>("compact_teacher/gt_path", compact_teacher_gt_path, string(""));
    nh.param<double>("compact_teacher/gt_max_time_diff",
                     compact_teacher_gt_max_time_diff, 0.05);
    nh.param<bool>("compact_teacher/interpolate", compact_teacher_interpolate, true);
    nh.param<bool>("compact_teacher/require_gt_for_mapping",
                   compact_teacher_require_gt_for_mapping, true);
    nh.param<bool>("compact_teacher/bias_reference_enable",
                   compact_teacher_bias_reference_enable, false);
    nh.param<bool>("compact_teacher/gravity_reference_enable",
                   compact_teacher_gravity_reference_enable, false);
    nh.param<string>("compact_teacher/bias_reference_path",
                     compact_teacher_bias_reference_path, string(""));
    nh.param<string>("compact_teacher/pure_bias_log_path",
                     compact_pure_bias_log_path, string(""));

    if (!compact_pure_bias_log_path.empty())
    {
        if (compact_teacher_enable || mlp_gate_enable)
        {
            ROS_FATAL("Pure bias logging requires both teacher and gate disabled");
            return 2;
        }
        compact_pure_bias_log_stream.open(compact_pure_bias_log_path.c_str());
        if (!compact_pure_bias_log_stream.is_open())
        {
            ROS_FATAL("Failed to open pure bias log: %s",
                      compact_pure_bias_log_path.c_str());
            return 2;
        }
        compact_pure_bias_log_stream << std::setprecision(17)
            << "frame_id,timestamp,bg_x,bg_y,bg_z,ba_x,ba_y,ba_z,"
               "grav_x,grav_y,grav_z\n";
    }

    if (compact_teacher_enable)
    {
        mlp_gate_enable = false;
        if (!compact_teacher_gt.loadTum(compact_teacher_gt_path))
        {
            ROS_FATAL("Failed to load compact teacher GT: %s", compact_teacher_gt_path.c_str());
            return 2;
        }
        if ((compact_teacher_bias_reference_enable ||
             compact_teacher_gravity_reference_enable) &&
            (compact_teacher_bias_reference_path.empty() ||
             !load_compact_teacher_bias_references(
                 compact_teacher_bias_reference_path)))
        {
            ROS_FATAL("Failed to load compact teacher state reference: %s",
                      compact_teacher_bias_reference_path.c_str());
            return 2;
        }
        sl_training::LoggerConfig logger_cfg;
        logger_cfg.enable = true;
        logger_cfg.path = compact_teacher_path;
        logger_cfg.save_H = false;
        logger_cfg.save_P = true;
        logger_cfg.stride = 1;
        logger_cfg.max_rows = -1;
        logger_cfg.precision = 10;
        logger_cfg.save_residual_buckets = true;
        logger_cfg.save_geometry_buckets = false;
        if (!compact_teacher_logger.open(logger_cfg))
        {
            ROS_FATAL("Failed to open compact teacher output: %s", compact_teacher_path.c_str());
            return 2;
        }
        ROS_INFO("Compact historical teacher enabled: GT rows=%zu output=%s bias_sync=%s gravity_sync=%s",
                 compact_teacher_gt.size(), compact_teacher_path.c_str(),
                 compact_teacher_bias_reference_enable ? "true" : "false",
                 compact_teacher_gravity_reference_enable ? "true" : "false");
    }

    if (mlp_gate_enable)
    {
        if (mlp_gate_model_path.empty() ||
            !kf.load_mlp_gate_model(mlp_gate_model_path))
        {
            ROS_ERROR("Failed to load the minimal 436D/18D MLP gate model; disabling gate.");
            mlp_gate_enable = false;
        }
    }
    kf.set_mlp_gate_enable(mlp_gate_enable);

    cout << "Lidar_type: " << p_pre->lidar_type << endl;
    cout << "save trajectory to: " << traj_log_file << endl;
    // 初始化path的header（包括时间戳和帧id），path用于保存odemetry的路径
    path.header.stamp = ros::Time::now();
    path.header.frame_id = "camera_init";

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Subscriber sub_replay_barrier;
    if (deterministic_input_ack_enable)
    {
        deterministic_input_ack_pub = nh.advertise<std_msgs::Header>("input_ack", 200000);
        deterministic_processed_ack_pub = nh.advertise<std_msgs::Header>("processed_ack", 1000);
    }
    if (deterministic_replay_barrier_enable)
    {
        sub_replay_barrier = nh.subscribe<std_msgs::Header>(
            "replay_barrier", 1000, deterministic_replay_barrier_cbk);
    }
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>("cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>("cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>("cloud_effected", 100000);
    // ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>("/Laser_map", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry>("Odometry", 100000);
    ros::Publisher pubPath = nh.advertise<nav_msgs::Path>("path", 100000);

    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    if (deterministic_runtime_enable)
        ikdtree.set_async_rebuild_enabled(false);

    shared_ptr<ImuProcess> p_imu1(new ImuProcess());
    Lidar_T_wrt_IMU << VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU << MAT_FROM_ARRAY(extrinR);
    p_imu1->set_param(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU, V3D(gyr_cov, gyr_cov, gyr_cov), V3D(acc_cov, acc_cov, acc_cov),
                      V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov), V3D(b_acc_cov, b_acc_cov, b_acc_cov));

    signal(SIGINT, SigHandle); //当程序检测到signal信号（例如ctrl+c） 时  执行 SigHandle 函数
    ros::Rate rate(5000);

    while (ros::ok())
    {
        if (flg_exit)
            break;
        ros::spinOnce();

        if (deterministic_replay_barrier_enable &&
            deterministic_replay_barrier_times.empty())
        {
            rate.sleep();
            continue;
        }

        if (sync_packages(Measures)) //把一次的IMU和LIDAR数据打包到Measures
        {
            if (deterministic_replay_barrier_enable)
            {
                const double expected = deterministic_replay_barrier_times.front();
                deterministic_replay_barrier_times.pop_front();
                if (std::fabs(expected - Measures.lidar_beg_time) > 1e-6)
                {
                    ROS_FATAL("Deterministic barrier mismatch: expected %.9f got %.9f",
                              expected, Measures.lidar_beg_time);
                    return 3;
                }
            }
            DeterministicProcessedAckGuard processed_ack_guard;
            processed_ack_guard.enabled = deterministic_input_ack_enable &&
                deterministic_replay_barrier_enable;
            processed_ack_guard.timestamp = Measures.lidar_beg_time;
            cout << "----------------------------------------------" << endl;
            double t00 = omp_get_wtime();
            frame_count++;
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu1->first_lidar_time = first_lidar_time;
                if (compact_teacher_enable)
                {
                    const auto match = compact_teacher_gt.lookup(
                        first_lidar_time, compact_teacher_gt_max_time_diff,
                        compact_teacher_interpolate);
                    if (!match.valid)
                    {
                        ROS_WARN("No GT for initial lidar time %.6f; waiting", first_lidar_time);
                        continue;
                    }
                    state_ikfom initial = kf.get_x();
                    initial.offset_T_L_I = Lidar_T_wrt_IMU;
                    initial.offset_R_L_I = Sophus::SO3(Lidar_R_wrt_IMU);
                    apply_compact_teacher_state(make_compact_teacher_state(initial, match));
                }
                flg_first_scan = false;
                continue;
            }
            double t_pred = omp_get_wtime();
            p_imu1->Process(Measures, kf, feats_undistort);
            // Consume exactly one frame transition and immediately reset it so
            // all early-continue paths begin the next interval from identity.
            const Eigen::Matrix<double, 18, 18> phi_from_prev =
                kf.get_frame_transition();
            kf.reset_frame_transition();
            double t_pred_1 = omp_get_wtime();
            cout << "predict time: " << (t_pred_1 - t_pred) * 1000 << " ms" << endl;

            gt_trajectory_minimal::Match teacher_match;
            bool have_teacher_gt = false;
            state_ikfom teacher_forced_state;
            if (compact_teacher_enable)
            {
                teacher_match = compact_teacher_gt.lookup(
                    Measures.lidar_end_time, compact_teacher_gt_max_time_diff,
                    compact_teacher_interpolate);
                have_teacher_gt = teacher_match.valid;
                if (have_teacher_gt)
                    teacher_forced_state = make_compact_teacher_state(kf.get_x(), teacher_match);
            }

            //如果feats_undistort为空 ROS_WARN
            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                if (compact_teacher_enable && have_teacher_gt &&
                    frame_count % compact_teacher_interval == 0)
                    apply_compact_teacher_state(teacher_forced_state);
                continue;
            }

            double step_2_1 = omp_get_wtime();
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot.matrix() * state_point.offset_T_L_I;

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? false : true;

            lasermap_fov_segment(); //更新localmap边界，然后降采样当前帧点云

            //点云下采样
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            feats_down_size = feats_down_body->points.size();

            // std::cout << "feats_down_size :" << feats_down_size << std::endl;
            if (feats_down_size < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                if (compact_teacher_enable && have_teacher_gt &&
                    frame_count % compact_teacher_interval == 0)
                    apply_compact_teacher_state(teacher_forced_state);
                continue;
            }
            double step_2_2 = omp_get_wtime();
            // cout << "feats_down time: " << (step_2_2 - step_2_1) * 1000 << " ms" << endl;

            //初始化ikdtree(ikdtree为空时)
            if (ikdtree.Root_Node == nullptr)
            {
                if (compact_teacher_enable && have_teacher_gt)
                    apply_compact_teacher_state(teacher_forced_state);
                ikdtree.set_downsample_param(filter_size_map_min);
                feats_down_world->resize(feats_down_size);
                for (int i = 0; i < feats_down_size; i++)
                {
                    pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i])); // lidar坐标系转到世界坐标系
                }
                ikdtree.Build(feats_down_world->points); //根据世界坐标系下的点构建ikdtree
                continue;
            }

            if (compact_teacher_enable && compact_teacher_require_gt_for_mapping &&
                !have_teacher_gt)
            {
                ROS_WARN("Skip mapping frame %.6f: no teacher GT", Measures.lidar_end_time);
                continue;
            }

            if (0) // If you need to see map point, change to "if(1)"
            {
                PointVector().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
                // std::cout << "ikdtree size: " << featsFromMap->points.size() << std::endl;
            }
            double t_update_0 = omp_get_wtime();
            /*** iterated state estimation ***/
            Nearest_Points.resize(feats_down_size); //存储近邻点的vector
            int iter_num = 0;
            esekfom::compact_teacher_log_data teacher_log;
            kf.update_iterated_dyn_share_modified(
                LASER_POINT_COV, feats_down_body, ikdtree, Nearest_Points,
                NUM_MAX_ITERATIONS, extrinsic_est_en, iter_num,
                compact_teacher_enable ? &teacher_log : nullptr);
            double t_update = omp_get_wtime();
            double update_time = (t_update - t_update_0) * 1000;

            update_time_vec.push_back(update_time);
            iter_counts.push_back(iter_num + 1);

            cout << "update time: " << update_time << " ms" << endl;
            all_update_time += update_time;
            // cout << "predict estimation time: " << (t_update - t_pred) * 1000 << " ms" << endl;
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot.matrix() * state_point.offset_T_L_I;
            if (compact_pure_bias_log_stream.is_open())
            {
                compact_pure_bias_log_stream << frame_count << ","
                    << Measures.lidar_end_time;
                for (int axis = 0; axis < 3; ++axis)
                    compact_pure_bias_log_stream << "," << state_point.bg(axis);
                for (int axis = 0; axis < 3; ++axis)
                    compact_pure_bias_log_stream << "," << state_point.ba(axis);
                for (int axis = 0; axis < 3; ++axis)
                    compact_pure_bias_log_stream << "," << state_point.grav(axis);
                compact_pure_bias_log_stream << "\n";
            }
            if (compact_teacher_enable && have_teacher_gt)
            {
                // Rebuild from the raw posterior so unforced bias/gravity match
                // the historical x_gt target, then reset before map insertion.
                teacher_forced_state = make_compact_teacher_state(state_point, teacher_match);
                const bool reset_after_frame =
                    frame_count % compact_teacher_interval == 0;
                write_compact_teacher_row(Measures.lidar_end_time, frame_count,
                                          feats_down_size, teacher_log,
                                          teacher_forced_state, teacher_match,
                                          phi_from_prev, reset_after_frame);
                if (reset_after_frame)
                    apply_compact_teacher_state(teacher_forced_state);
            }

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            /*** add the feature points to map kdtree ***/
            feats_down_world->resize(feats_down_size);

            // double t_map_0 = omp_get_wtime();
            map_incremental();
            // double t_map_1 = omp_get_wtime();
            // cout << "update time: " << (t_update - t_update_0) * 1000 << " ms" << endl;
            // cout << "map_incremental time: " << (t_map_1 - t_map_0) * 1000 << " ms" << endl;

            /******* Publish points *******/
            if (path_en)
                publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)
                publish_frame_world(pubLaserCloudFull);
            if (scan_pub_en && scan_body_pub_en)
                publish_frame_body(pubLaserCloudFull_body);
            // publish_map(pubLaserCloudMap);

            double t11 = omp_get_wtime();
            all_time += (t11 - t00) * 1000;
            std::cout << "feats_down_size: " << feats_down_size << "  Whole mapping time(ms):  " << (t11 - t00) * 1000 << std::endl
                      << std::endl;
        }

        rate.sleep();
    }

    /**************** save traj ****************/
    printf("all_frames: %d, all_time(ms): %0.6f, average_time(ms): %0.6f\n, average_time(ms): %0.6f\n", frame_count, all_time, all_time / frame_count, all_update_time / frame_count);
    // cout << "*******************average_time(ms)************************* " << all_time / frame_count << endl;
    // string traj_file = "/home/zj/workspace/zc_paper_ws/traj_compare/inva-fast-lio-out/traj.txt";
    cout << "finishing mapping" << endl;
    std::ofstream ofs;
    ofs.open(traj_log_file, std::ios::out);
    if (!ofs.is_open()) {
        cout << "Failed to open traj_file: " << traj_log_file;
        return 0;
    }
    // ofs << "#timestamp x y z q_x q_y q_z q_w" << std::endl;
    for (const auto &p : path.poses) {
        ofs << std::fixed << std::setprecision(6) << p.header.stamp.toSec() << " " << std::setprecision(15)
            << p.pose.position.x << " " << p.pose.position.y << " " << p.pose.position.z << " " << p.pose.orientation.x
            << " " << p.pose.orientation.y << " " << p.pose.orientation.z << " " << p.pose.orientation.w << std::endl;
    }
    ofs.close();

    string iter_count_file = "/home/zj/workspace/zc_paper_ws/final_figure/inva_lio_iter_count.txt";
    std::ofstream ofs_1;
    ofs_1.open(iter_count_file, std::ios::out);
    if (!ofs_1.is_open()) {
        cout << "Failed to open iter_count_file: " << iter_count_file;
        return 0;
    }
    for (const auto &cnt : iter_counts) {
        ofs_1 << cnt << std::endl;
    }
    ofs_1.close();

    std::ofstream ofs_2;
    string update_time_count_file = "/home/zj/workspace/zc_paper_ws/final_figure/inva_lio_average_update_time.txt";
    ofs_2.open(update_time_count_file, std::ios::out);
    if (!ofs_2.is_open()) {
        cout << "Failed to open traj_file: " << update_time_count_file;
        return 0;
    }
    // ofs << "#timestamp x y z q_x q_y q_z q_w" << std::endl;
    for (const auto &p : update_time_vec) {
        ofs_2 << std::fixed << std::setprecision(6) << p << std::endl;
    }
    ofs_2.close();

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    // if (pcl_wait_save->size() > 0 && pcd_save_en)
    // {
    //     pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    //     for (size_t i = 1; i <= pcd_index; i++)
    //     {
    //         pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_temp(new pcl::PointCloud<pcl::PointXYZ>);
    //         string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(i) + string(".pcd"));
    //         pcl::PCDReader reader;
    //         reader.read(all_points_dir, *cloud_temp);
    //         *cloud = *cloud + *cloud_temp;
    //     }

    //     string file_name = string("GlobalMap.pcd");
    //     string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
    //     pcl::PCDWriter pcd_writer;
    //     cout << "current scan saved to /PCD/" << file_name << endl;
    //     pcd_writer.writeBinary(all_points_dir, *cloud);

    //     //////////////////////////////////////
    //     PointVector().swap(ikdtree.PCL_Storage);
    //     ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
    //     featsFromMap->clear();
    //     featsFromMap->points = ikdtree.PCL_Storage;
    //     std::cout << "ikdtree size: " << featsFromMap->points.size() << std::endl;
    //     string file_name1 = string("GlobalMap_ikdtree.pcd");
    //     pcl::PCDWriter pcd_writer1;
    //     string all_points_dir1(string(string(ROOT_DIR) + "PCD/") + file_name1);
    //     cout << "current scan saved to /PCD/" << file_name1 << endl;
    //     pcd_writer1.writeBinary(all_points_dir1, *featsFromMap);
    // }

    return 0;
}
