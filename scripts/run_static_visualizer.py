#!/usr/bin/env python3

"""Static DSG Visualizer - Visualize a Dynamic Scene Graph from JSON using Rerun."""

import argparse
import numpy as np
import rerun as rr
from pathlib import Path
import atexit
import shutil
import socket
import subprocess
import time
import textwrap
import traceback
from scipy.spatial.transform import Rotation
import re

import spark_dsg
from spark_dsg import (
	DynamicSceneGraph,
	DsgLayers,
	NodeSymbol,
	SceneGraphNode,
	LayerView,
	BoundingBoxType
)

from daaam.utils.static_visualizer import StaticDSGVisualizer

# Layer ID to name mapping - use string layer names directly
LAYER_NAMES = {
	DsgLayers.OBJECTS: "objects_agents",
	DsgLayers.PLACES: "places",
	DsgLayers.ROOMS: "rooms",
	DsgLayers.BUILDINGS: "buildings",
	DsgLayers.AGENTS: "objects_agents",
}

# Get numeric IDs for color mapping
OBJECTS_ID = DsgLayers.name_to_layer_id(DsgLayers.OBJECTS)
PLACES_ID = DsgLayers.name_to_layer_id(DsgLayers.PLACES)
ROOMS_ID = DsgLayers.name_to_layer_id(DsgLayers.ROOMS)
BUILDINGS_ID = DsgLayers.name_to_layer_id(DsgLayers.BUILDINGS)
AGENTS_ID = DsgLayers.name_to_layer_id(DsgLayers.AGENTS)

LAYER_COLORS = {
	OBJECTS_ID: [255, 0, 0],
	PLACES_ID: [0, 255, 0],
	ROOMS_ID: [0, 0, 255],
	BUILDINGS_ID: [255, 255, 0],
	AGENTS_ID: [255, 0, 255],
}


def _wait_for_port(port, timeout=15.0):
	"""Wait until localhost:port accepts TCP connections."""
	deadline = time.monotonic() + timeout
	while time.monotonic() < deadline:
		try:
			with socket.create_connection(("127.0.0.1", port), timeout=0.25):
				return
		except OSError:
			time.sleep(0.2)
	raise RuntimeError(f"Timed out waiting for localhost:{port}")


def _start_rerun_web_server(web_port, grpc_port, server_memory_limit):
	"""Start Rerun CLI in web-server mode and keep it tied to this process."""
	rerun_bin = shutil.which("rerun")
	if rerun_bin is None:
		raise RuntimeError("Could not find the 'rerun' CLI on PATH")

	log_path = Path("/tmp") / f"daaam_rerun_server_{web_port}_{grpc_port}.log"
	log_file = log_path.open("ab", buffering=0)
	cmd = [
		rerun_bin,
		"--serve-web",
		"--web-viewer-port",
		str(web_port),
		"--port",
		str(grpc_port),
		"--server-memory-limit",
		server_memory_limit,
	]
	proc = subprocess.Popen(
		cmd,
		stdout=log_file,
		stderr=subprocess.STDOUT,
		start_new_session=True,
	)

	def cleanup():
		if proc.poll() is None:
			proc.terminate()
			try:
				proc.wait(timeout=5)
			except subprocess.TimeoutExpired:
				proc.kill()
		log_file.close()

	atexit.register(cleanup)
	_wait_for_port(web_port)
	_wait_for_port(grpc_port)
	return proc, log_path

def parse_arguments():
	parser = argparse.ArgumentParser(
		description="Visualize a Dynamic Scene Graph from JSON using Rerun",
		epilog="Example: python static_visualizer.py --dsg output/dsg.json --log-object-meshes"
	)
	parser.add_argument(
		"--dsg",
		type=str,
		default="/path/to/clustered_dsg_with_summaries.json",
		help="Path to the DSG JSON file"
	)
	parser.add_argument(
		"--color-map",
		type=str,
		default="/path/to/daaam_ros/config/labels_pseudo.csv",
		help="Path to the color map CSV file (optional)"
	)
	parser.add_argument(
		"--gt-dsgs",
		type=str,
		default="",
		help="Path to ground truth DSG directory or single JSON file (optional)"
	)
	parser.add_argument(
		"--log-object-meshes",
		action="store_true",
		help="Enable logging of individual object meshes"
	)
	parser.add_argument(
		"--spawn",
		action="store_true",
		default=None,
		help="Spawn Rerun viewer (default: True, or False when --save-rrd is set)"
	)
	parser.add_argument(
		"--no-spawn",
		dest="spawn",
		action="store_false",
		help="Don't spawn Rerun viewer"
	)
	parser.add_argument(
		"--save-rrd",
		type=str,
		default=None,
		help="Save the visualization to a single Rerun .rrd file"
	)
	parser.add_argument(
		"--final-preset",
		type=str,
		choices=["none", "coda"],
		default="none",
		help="Apply presentation-oriented defaults for a final dataset (default: none)"
	)
	label_group = parser.add_mutually_exclusive_group()
	label_group.add_argument(
		"--show-node-labels",
		dest="show_node_labels",
		action="store_true",
		default=None,
		help="Show node labels in Rerun"
	)
	label_group.add_argument(
		"--hide-node-labels",
		dest="show_node_labels",
		action="store_false",
		help="Hide node labels in Rerun"
	)
	parser.add_argument(
		"--summary-panel",
		action="store_true",
		default=False,
		help="Log a markdown summary panel into the Rerun recording"
	)
	parser.add_argument(
		"--dynamic-composition",
		action="store_true",
		default=False,
		help="Log a staged cumulative composition over the Rerun composition_step timeline"
	)
	parser.add_argument(
		"--dynamic-bins",
		type=int,
		default=24,
		help="Number of object/background bins for --dynamic-composition (default: 24)"
	)
	parser.add_argument(
		"--sensor-timeline",
		action="store_true",
		default=False,
		help="Log cumulative map growth on the real relative sensor_time timeline"
	)
	parser.add_argument(
		"--sensor-bins",
		type=int,
		default=60,
		help="Number of evenly spaced sensor-time bins for --sensor-timeline (default: 60)"
	)
	parser.add_argument(
		"--web-viewer",
		action="store_true",
		default=False,
		help="Serve the Rerun web viewer over HTTP instead of spawning the native viewer"
	)
	parser.add_argument(
		"--web-port",
		type=int,
		default=9090,
		help="HTTP port for the Rerun web viewer (default: 9090)"
	)
	parser.add_argument(
		"--grpc-port",
		type=int,
		default=9876,
		help="gRPC port for Rerun SDK data when using --web-viewer (default: 9876)"
	)
	parser.add_argument(
		"--server-memory-limit",
		type=str,
		default="75%",
		help="Memory limit for the Rerun web server buffer (default: 75%%)"
	)
	parser.add_argument(
		"--connect-url",
		type=str,
		default=None,
		help="Connect to an existing Rerun gRPC server, e.g. rerun+http://127.0.0.1:9877/proxy"
	)
	parser.add_argument(
		"--z-offset-objects",
		type=float,
		default=0.0,
		help="Z-offset for objects layer in meters (default: 0.0)"
	)
	parser.add_argument(
		"--z-offset-places",
		type=float,
		default=10.0,
		help="Z-offset for places/traversability layer in meters (default: 10.0)"
	)
	parser.add_argument(
		"--z-offset-rooms",
		type=float,
		default=20.0,
		help="Z-offset for rooms layer in meters (default: 20.0)"
	)
	parser.add_argument(
		"--z-offset-buildings",
		type=float,
		default=40.0,
		help="Z-offset for buildings layer in meters (default: 40.0)"
	)
	parser.add_argument(
		"--z-offset-gt",
		type=float,
		default=0.0,
		help="Z-offset for ground truth objects in meters (default: 0.0)"
	)
	parser.add_argument(
		"--interlayer-edge-subsample",
		type=int,
		default=1,
		help="Show every Nth interlayer edge (default: 1 = all edges)"
	)
	parser.add_argument(
		"--object-subsample-grid-size",
		type=float,
		default=None,
		help="Grid size in meters for spatial object downsampling (default: None = disabled)"
	)
	parser.add_argument(
		"--log-regions-separately",
		action="store_true",
		default=False,
		help="Log each region (room + traversability) to separate entity paths for independent coloring"
	)

	args = parser.parse_args()
	return args

def main():
	"""Main entry point."""
	args = parse_arguments()
	if args.final_preset == "coda":
		if args.show_node_labels is None:
			args.show_node_labels = False
		if args.interlayer_edge_subsample == 1:
			args.interlayer_edge_subsample = 8
		if args.z_offset_places == 10.0:
			args.z_offset_places = 6.0
		if args.z_offset_rooms == 20.0:
			args.z_offset_rooms = 12.0
		if args.z_offset_buildings == 40.0:
			args.z_offset_buildings = 18.0
		args.log_regions_separately = True
		args.summary_panel = True
	elif args.show_node_labels is None:
		args.show_node_labels = True

	if args.spawn is None:
		args.spawn = False if args.save_rrd else True

	if args.dynamic_composition and args.sensor_timeline:
		raise ValueError("--dynamic-composition and --sensor-timeline are separate modes; choose one")

	if args.web_viewer and args.web_port == args.grpc_port:
		raise ValueError("--web-port and --grpc-port must be different when using --web-viewer")
	
	# Check if file exists
	if not Path(args.dsg).exists():
		print(f"Error: DSG file not found: {args.dsg}")
		exit(1)

	# Build layer z-offsets dict from command-line arguments
	layer_z_offsets = {
		OBJECTS_ID: args.z_offset_objects,
		(3, 2): args.z_offset_places,  # TRAVERSABILITY layer (layer 3, partition 2)
		ROOMS_ID: args.z_offset_rooms,
		BUILDINGS_ID: args.z_offset_buildings,
		AGENTS_ID: args.z_offset_objects,  # Share offset with objects
		10: args.z_offset_gt,  # GT_OBJECTS layer
	}

	connect_url = args.connect_url
	if args.web_viewer:
		_, server_log_path = _start_rerun_web_server(
			args.web_port,
			args.grpc_port,
			args.server_memory_limit,
		)
		connect_url = f"rerun+http://127.0.0.1:{args.grpc_port}/proxy"
		print(f"\nRerun web viewer: http://localhost:{args.web_port}")
		print(f"Rerun server URL: {connect_url}")
		print(f"Rerun server log: {server_log_path}")

	# Create and run visualizer. In web/connect mode, avoid spawning the native viewer;
	# logs are buffered by the SDK until rr.connect_grpc attaches the sink below.
	visualizer = StaticDSGVisualizer(
		args.dsg,
		gt_dsg_path=args.gt_dsgs,
		color_map_path=args.color_map,
		log_object_meshes=args.log_object_meshes,
		spawn=args.spawn and not args.web_viewer and not connect_url,
		layer_z_offsets=layer_z_offsets,
		interlayer_edge_subsample=args.interlayer_edge_subsample,
		object_subsample_grid_size=args.object_subsample_grid_size,
		log_regions_separately=args.log_regions_separately,
		save_rrd_path=args.save_rrd,
		show_node_labels=args.show_node_labels,
		log_summary_panel=args.summary_panel,
		dynamic_composition=args.dynamic_composition,
		dynamic_bins=args.dynamic_bins,
		sensor_timeline=args.sensor_timeline,
		sensor_bins=args.sensor_bins,
	)

	if connect_url:
		rr.connect_grpc(connect_url, flush_timeout_sec=None)
		print(f"Connected Rerun SDK to: {connect_url}")

	visualizer.visualize()

	if args.save_rrd and not (args.spawn or args.web_viewer or connect_url):
		rr.disconnect()
		rrd_path = Path(args.save_rrd)
		if rrd_path.exists():
			print(f"Saved Rerun recording: {rrd_path} ({rrd_path.stat().st_size / (1024 * 1024):.1f} MiB)")
	
	# Keep the script running if spawned or serving the web viewer
	if args.spawn or args.web_viewer:
		print("\nVisualization ready. Press Ctrl+C to exit.")
		try:
			import time
			while True:
				time.sleep(1)
		except KeyboardInterrupt:
			print("\nExiting...")


if __name__ == "__main__":
	main()
