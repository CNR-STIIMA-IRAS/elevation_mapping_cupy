// ROS 2 node for the convex plane decomposition pipeline (Grandia et al.), ported from the ROS 1
// ConvexPlaneDecompositionRos.cpp / ConvexPlaneDecompositionNode.cpp, which are kept for reference but not built.
//
// Subscribes to a grid_map_msgs/GridMap elevation map, runs the PlaneDecompositionPipeline on a robot-centred submap
// and publishes:
//   ~/planar_terrain  convex_plane_decomposition_msgs/PlanarTerrain  (segmented planar regions with insets)
//   ~/filtered_map    grid_map_msgs/GridMap  (pipeline layers + elevation_raw + segmentation, for RViz)
//   ~/boundaries      visualization_msgs/MarkerArray  (region boundaries)
//   ~/insets          visualization_msgs/MarkerArray  (region insets)
//
// Optional closing_radius (cells): a grayscale closing (dilate, then erode) of the submap before segmentation. It fills
// grooves up to 2 * closing_radius cells wide without moving obstacle outlines, e.g. the dip a 2.5D map gets on an
// H-beam's solid top flange (a map artefact). Keep 2 * radius * resolution below the foot diameter so no
// real trench is filled over. Unobserved (NaN) cells stay NaN.
//
// Differences from ROS 1: the map must already be in target_frame_id (Jazzy's grid_map_cv has no
// getTransformedMap); maps are processed in the subscription callback instead of a fixed-rate spin loop, and a map
// arriving within 1/max_frequency of the previous processed one is skipped.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <grid_map_core/GridMap.hpp>
#include <grid_map_msgs/msg/grid_map.hpp>
#include <grid_map_ros/GridMapRosConverter.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <convex_plane_decomposition/PlaneDecompositionPipeline.h>
#include <convex_plane_decomposition/Timer.h>
#include <convex_plane_decomposition_msgs/msg/planar_terrain.hpp>

#include "convex_plane_decomposition_ros/MessageConversion.h"
#include "convex_plane_decomposition_ros/ParameterLoading.h"
#include "convex_plane_decomposition_ros/RosVisualizations.h"

namespace convex_plane_decomposition {

class ConvexPlaneDecompositionRos2Node : public rclcpp::Node {
 public:
  explicit ConvexPlaneDecompositionRos2Node(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
      : rclcpp::Node("convex_plane_decomposition", options) {
    elevationMapTopic_ = declare_parameter<std::string>("elevation_topic", "/elevation_mapping/elevation_map");
    elevationLayer_ = declare_parameter<std::string>("height_layer", "elevation");
    targetFrameId_ = declare_parameter<std::string>("target_frame_id", "odom");
    subMapWidth_ = declare_parameter<double>("submap.width", 3.0);
    subMapLength_ = declare_parameter<double>("submap.length", 3.0);
    publishToController_ = declare_parameter<bool>("publish_to_controller", true);
    publishVisualization_ = declare_parameter<bool>("publish_visualization", true);
    maxFrequency_ = declare_parameter<double>("max_frequency", 10.0);
    markerLineWidth_ = declare_parameter<double>("marker_line_width", 0.01);
    closingRadius_ = static_cast<int>(declare_parameter<int>("closing_radius", 0));

    PlaneDecompositionPipeline::Config config;
    config.preprocessingParameters = loadPreprocessingParameters(this, "preprocessing/");
    config.contourExtractionParameters = loadContourExtractionParameters(this, "contour_extraction/");
    config.ransacPlaneExtractorParameters = loadRansacPlaneExtractorParameters(this, "ransac_plane_refinement/");
    config.slidingWindowPlaneExtractorParameters =
        loadSlidingWindowPlaneExtractorParameters(this, "sliding_window_plane_extractor/");
    config.postprocessingParameters = loadPostprocessingParameters(this, "postprocessing/");
    pipeline_ = std::make_unique<PlaneDecompositionPipeline>(config);

    regionPublisher_ =
        create_publisher<convex_plane_decomposition_msgs::msg::PlanarTerrain>("~/planar_terrain", rclcpp::QoS(1));
    filteredMapPublisher_ = create_publisher<grid_map_msgs::msg::GridMap>("~/filtered_map", rclcpp::QoS(1));
    boundaryPublisher_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/boundaries", rclcpp::QoS(1));
    insetPublisher_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/insets", rclcpp::QoS(1));
    elevationMapSubscriber_ = create_subscription<grid_map_msgs::msg::GridMap>(
        elevationMapTopic_, rclcpp::QoS(1),
        [this](grid_map_msgs::msg::GridMap::ConstSharedPtr message) { callback(*message); });

    RCLCPP_INFO(get_logger(), "Segmenting '%s' layer of %s in frame '%s' (submap %.1f x %.1f m, <= %.1f Hz)",
                elevationLayer_.c_str(), elevationMapTopic_.c_str(), targetFrameId_.c_str(), subMapLength_,
                subMapWidth_, maxFrequency_);
  }

  ~ConvexPlaneDecompositionRos2Node() override {
    if (callbackTimer_.getNumTimedIntervals() == 0 || pipeline_ == nullptr) {
      return;
    }
    std::stringstream info;
    info << std::fixed << std::setprecision(2);
    info << "Plane decomposition timing over " << callbackTimer_.getNumTimedIntervals()
         << " maps (average / max [ms]):"
         << "\n  pre-process        " << pipeline_->getPrepocessTimer().getAverageInMilliseconds() << " / "
         << pipeline_->getPrepocessTimer().getMaxIntervalInMilliseconds()
         << "\n  sliding window     " << pipeline_->getSlidingWindowTimer().getAverageInMilliseconds() << " / "
         << pipeline_->getSlidingWindowTimer().getMaxIntervalInMilliseconds()
         << "\n  contour extraction " << pipeline_->getContourExtractionTimer().getAverageInMilliseconds() << " / "
         << pipeline_->getContourExtractionTimer().getMaxIntervalInMilliseconds()
         << "\n  post-process       " << pipeline_->getPostprocessTimer().getAverageInMilliseconds() << " / "
         << pipeline_->getPostprocessTimer().getMaxIntervalInMilliseconds()
         << "\n  total callback     " << callbackTimer_.getAverageInMilliseconds() << " / "
         << callbackTimer_.getMaxIntervalInMilliseconds();
    RCLCPP_INFO(get_logger(), "%s", info.str().c_str());
  }

 private:
  void callback(const grid_map_msgs::msg::GridMap& message) {
    const rclcpp::Time now = get_clock()->now();
    if (maxFrequency_ > 0.0 && lastProcessed_.nanoseconds() > 0 &&
        (now - lastProcessed_).seconds() < 1.0 / maxFrequency_) {
      return;
    }
    lastProcessed_ = now;
    callbackTimer_.startTimer();

    grid_map::GridMap messageMap;
    if (!grid_map::GridMapRosConverter::fromMessage(message, messageMap, {elevationLayer_}, false, false) ||
        !messageMap.exists(elevationLayer_)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Map has no '%s' layer", elevationLayer_.c_str());
      callbackTimer_.endTimer();
      return;
    }
    if (!messageMap.get(elevationLayer_).array().isFinite().any()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Map does not contain any finite values yet");
      callbackTimer_.endTimer();
      return;
    }
    if (messageMap.getFrameId() != targetFrameId_) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                            "Map frame '%s' differs from target_frame_id '%s'; map transforms are not supported",
                            messageMap.getFrameId().c_str(), targetFrameId_.c_str());
      callbackTimer_.endTimer();
      return;
    }

    // Robot-centred submap. Snap the centre to a cell centre so the submap size stays constant.
    grid_map::Index centerIndex;
    grid_map::Position centerPosition;
    messageMap.getIndex(messageMap.getPosition(), centerIndex);
    messageMap.getPosition(centerIndex, centerPosition);
    bool success = false;
    grid_map::GridMap elevationMap =
        messageMap.getSubmap(centerPosition, grid_map::Length(subMapLength_, subMapWidth_), success);
    if (!success) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Could not extract submap");
      callbackTimer_.endTimer();
      return;
    }
    elevationMap.convertToDefaultStartIndex();
    const grid_map::Matrix elevationRaw = elevationMap.get(elevationLayer_);
    if (closingRadius_ > 0) {
      grayscaleClosing(elevationMap.get(elevationLayer_), closingRadius_);
    }

    pipeline_->update(std::move(elevationMap), elevationLayer_);
    auto& planarTerrain = pipeline_->getPlanarTerrain();

    if (publishToController_) {
      regionPublisher_->publish(toMessage(planarTerrain));
    }

    if (publishVisualization_) {
      planarTerrain.gridMap.add("elevation_raw", elevationRaw);
      planarTerrain.gridMap.add("segmentation");
      pipeline_->getSegmentation(planarTerrain.gridMap.get("segmentation"));
      filteredMapPublisher_->publish(*grid_map::GridMapRosConverter::toMessage(planarTerrain.gridMap));
      boundaryPublisher_->publish(convertBoundariesToRosMarkers(planarTerrain.planarRegions,
                                                                planarTerrain.gridMap.getFrameId(),
                                                                planarTerrain.gridMap.getTimestamp(), markerLineWidth_));
      insetPublisher_->publish(convertInsetsToRosMarkers(planarTerrain.planarRegions,
                                                         planarTerrain.gridMap.getFrameId(),
                                                         planarTerrain.gridMap.getTimestamp(), markerLineWidth_));
    }
    callbackTimer_.endTimer();
  }

  // Grayscale closing of finite cells; NaN cells are ignored by both passes and stay NaN.
  static void grayscaleClosing(grid_map::Matrix& data, int radius) {
    const int rows = static_cast<int>(data.rows());
    const int cols = static_cast<int>(data.cols());
    auto pass = [&](const grid_map::Matrix& in, grid_map::Matrix& out, bool dilate) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          if (!std::isfinite(in(r, c))) {
            out(r, c) = in(r, c);
            continue;
          }
          float best = in(r, c);
          for (int dr = -radius; dr <= radius; ++dr) {
            for (int dc = -radius; dc <= radius; ++dc) {
              const int rr = r + dr;
              const int cc = c + dc;
              if (rr < 0 || rr >= rows || cc < 0 || cc >= cols || !std::isfinite(in(rr, cc))) {
                continue;
              }
              best = dilate ? std::max(best, in(rr, cc)) : std::min(best, in(rr, cc));
            }
          }
          out(r, c) = best;
        }
      }
    };
    grid_map::Matrix dilated(rows, cols);
    pass(data, dilated, true);
    pass(dilated, data, false);
  }

  std::string elevationMapTopic_;
  std::string elevationLayer_;
  std::string targetFrameId_;
  double subMapWidth_{3.0};
  double subMapLength_{3.0};
  bool publishToController_{true};
  bool publishVisualization_{true};
  double maxFrequency_{10.0};
  double markerLineWidth_{0.01};
  int closingRadius_{0};
  rclcpp::Time lastProcessed_{0, 0, RCL_ROS_TIME};

  rclcpp::Subscription<grid_map_msgs::msg::GridMap>::SharedPtr elevationMapSubscriber_;
  rclcpp::Publisher<convex_plane_decomposition_msgs::msg::PlanarTerrain>::SharedPtr regionPublisher_;
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr filteredMapPublisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr boundaryPublisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr insetPublisher_;

  std::unique_ptr<PlaneDecompositionPipeline> pipeline_;
  Timer callbackTimer_;
};

}  // namespace convex_plane_decomposition

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<convex_plane_decomposition::ConvexPlaneDecompositionRos2Node>());
  rclcpp::shutdown();
  return 0;
}
